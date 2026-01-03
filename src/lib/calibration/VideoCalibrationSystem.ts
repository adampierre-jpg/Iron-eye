/**
 * VideoCalibrationSystem - Height calibration from pose landmarks
 *
 * Calibrates the pixel-to-meter conversion by measuring the user's
 * height from ankle to nose, plus estimated head offset.
 *
 * Flow:
 * 1. User stands tall during countdown
 * 2. System captures ankle-to-nose distance
 * 3. Applies head offset for full height estimate
 * 4. Calculates meters-per-normalized-unit conversion
 */

export interface CalibrationResult {
	success: boolean;
	heightMeters: number;        // Estimated user height
	floorY: number;              // Normalized Y at floor (ankle level)
	overheadY: number;           // Normalized Y at overhead position
	metersPerNorm: number;       // Conversion factor
	error?: string;
}

export interface CalibrationPose {
	ankleY: number;     // Normalized Y of ankle
	noseY: number;      // Normalized Y of nose
	shoulderY: number;  // For validation
	hipY: number;       // For validation
	confidence: number; // Pose detection confidence
}

type CalibrationState = 'IDLE' | 'COUNTDOWN' | 'CAPTURING' | 'COMPLETE' | 'FAILED';

export class VideoCalibrationSystem {
	private state: CalibrationState = 'IDLE';
	private countdownSeconds: number = 3;
	private countdownRemaining: number = 0;
	private countdownStartTime: number = 0;

	// Captured samples during calibration
	private samples: CalibrationPose[] = [];
	private minSamples: number = 10;
	private maxSamples: number = 30;

	// Calibration result
	private result: CalibrationResult | null = null;

	// Head offset estimation (nose to top of head)
	private headOffsetRatio: number = 0.12; // ~12% of height above nose

	// Default height if calibration fails
	private defaultHeightMeters: number = 1.75;

	// Callbacks
	private onCountdownTick?: (remaining: number) => void;
	private onComplete?: (result: CalibrationResult) => void;
	private onStateChange?: (state: CalibrationState) => void;

	constructor() {}

	/**
	 * Set callback for countdown updates
	 */
	setOnCountdownTick(callback: (remaining: number) => void): void {
		this.onCountdownTick = callback;
	}

	/**
	 * Set callback for calibration complete
	 */
	setOnComplete(callback: (result: CalibrationResult) => void): void {
		this.onComplete = callback;
	}

	/**
	 * Set callback for state changes
	 */
	setOnStateChange(callback: (state: CalibrationState) => void): void {
		this.onStateChange = callback;
	}

	/**
	 * Start calibration with countdown
	 */
	startCalibration(countdownSeconds: number = 3): void {
		this.countdownSeconds = countdownSeconds;
		this.countdownRemaining = countdownSeconds;
		this.countdownStartTime = Date.now();
		this.samples = [];
		this.result = null;
		this.setState('COUNTDOWN');
	}

	/**
	 * Update calibration state - call every frame
	 */
	update(pose: CalibrationPose | null): void {
		switch (this.state) {
			case 'COUNTDOWN':
				this.updateCountdown();
				break;

			case 'CAPTURING':
				if (pose && pose.confidence > 0.7) {
					this.captureSample(pose);
				}
				break;

			default:
				break;
		}
	}

	private updateCountdown(): void {
		const elapsed = (Date.now() - this.countdownStartTime) / 1000;
		const remaining = Math.ceil(this.countdownSeconds - elapsed);

		if (remaining !== this.countdownRemaining) {
			this.countdownRemaining = remaining;
			this.onCountdownTick?.(remaining);
		}

		if (remaining <= 0) {
			this.setState('CAPTURING');
		}
	}

	private captureSample(pose: CalibrationPose): void {
		// Validate pose is reasonable (standing upright)
		const ankleToNose = pose.ankleY - pose.noseY;
		const shoulderToHip = pose.hipY - pose.shoulderY;

		// Basic sanity checks
		if (ankleToNose < 0.3 || ankleToNose > 0.9) {
			// Invalid - person not standing or too close/far
			return;
		}

		if (shoulderToHip < 0.05 || shoulderToHip > 0.3) {
			// Invalid torso proportions
			return;
		}

		this.samples.push(pose);

		if (this.samples.length >= this.maxSamples) {
			this.finishCalibration();
		}
	}

	private finishCalibration(): void {
		if (this.samples.length < this.minSamples) {
			this.result = {
				success: false,
				heightMeters: this.defaultHeightMeters,
				floorY: 0.95,
				overheadY: 0.05,
				metersPerNorm: this.defaultHeightMeters / 0.9,
				error: 'Not enough valid samples'
			};
			this.setState('FAILED');
			return;
		}

		// Calculate median values for stability
		const sortedAnkleY = this.samples.map(s => s.ankleY).sort((a, b) => a - b);
		const sortedNoseY = this.samples.map(s => s.noseY).sort((a, b) => a - b);

		const medianIdx = Math.floor(this.samples.length / 2);
		const ankleY = sortedAnkleY[medianIdx];
		const noseY = sortedNoseY[medianIdx];

		// Calculate height from ankle to nose
		const ankleToNoseNorm = ankleY - noseY;

		// Estimate full height with head offset
		const fullHeightNorm = ankleToNoseNorm / (1 - this.headOffsetRatio);

		// Calculate overhead position (above head)
		const headOffset = fullHeightNorm * this.headOffsetRatio;
		const overheadY = noseY - headOffset - 0.1; // Extra reach overhead

		// Estimate floor position (slightly below ankle)
		const floorY = Math.min(ankleY + 0.02, 0.98);

		// Calculate meters per normalized unit
		// Assuming average height if not provided
		const estimatedHeightMeters = this.estimateHeightFromProportions();
		const metersPerNorm = estimatedHeightMeters / fullHeightNorm;

		this.result = {
			success: true,
			heightMeters: estimatedHeightMeters,
			floorY,
			overheadY: Math.max(overheadY, 0.02),
			metersPerNorm
		};

		this.setState('COMPLETE');
		this.onComplete?.(this.result);
	}

	/**
	 * Estimate height from body proportions
	 * Uses standard anthropometric ratios
	 */
	private estimateHeightFromProportions(): number {
		if (this.samples.length === 0) return this.defaultHeightMeters;

		// Average the samples
		const avgSample = this.samples.reduce(
			(acc, s) => ({
				ankleY: acc.ankleY + s.ankleY / this.samples.length,
				noseY: acc.noseY + s.noseY / this.samples.length,
				shoulderY: acc.shoulderY + s.shoulderY / this.samples.length,
				hipY: acc.hipY + s.hipY / this.samples.length,
				confidence: 1
			}),
			{ ankleY: 0, noseY: 0, shoulderY: 0, hipY: 0, confidence: 1 }
		);

		// Use torso-to-height ratio (~30% of height)
		const torsoNorm = avgSample.hipY - avgSample.shoulderY;
		const estimatedFromTorso = torsoNorm / 0.3;

		// Use leg-to-height ratio (~47% of height from ankle to hip)
		const legNorm = avgSample.ankleY - avgSample.hipY;
		const estimatedFromLeg = legNorm / 0.47;

		// Average the estimates
		const avgNormHeight = (estimatedFromTorso + estimatedFromLeg) / 2;

		// Convert to meters (assuming 1.0 normalized = ~1.8m average viewing height)
		// This is approximate - actual calibration would need known reference
		return avgNormHeight * 1.8;
	}

	/**
	 * Force complete calibration with current samples
	 */
	forceComplete(): void {
		if (this.state === 'CAPTURING') {
			this.finishCalibration();
		}
	}

	/**
	 * Cancel calibration
	 */
	cancel(): void {
		this.setState('IDLE');
		this.samples = [];
	}

	/**
	 * Reset and allow recalibration
	 */
	reset(): void {
		this.state = 'IDLE';
		this.samples = [];
		this.result = null;
	}

	private setState(state: CalibrationState): void {
		this.state = state;
		this.onStateChange?.(state);
	}

	/**
	 * Get current state
	 */
	getState(): CalibrationState {
		return this.state;
	}

	/**
	 * Get countdown remaining
	 */
	getCountdownRemaining(): number {
		return this.countdownRemaining;
	}

	/**
	 * Check if calibration is complete
	 */
	isCalibrated(): boolean {
		return this.state === 'COMPLETE' && this.result?.success === true;
	}

	/**
	 * Get calibration result
	 */
	getResult(): CalibrationResult | null {
		return this.result;
	}

	/**
	 * Get number of samples captured
	 */
	getSampleCount(): number {
		return this.samples.length;
	}

	/**
	 * Set user's known height for better accuracy
	 */
	setKnownHeight(heightMeters: number): void {
		this.defaultHeightMeters = heightMeters;
		if (this.result) {
			// Recalculate with known height
			const ankleToOverhead = this.result.floorY - this.result.overheadY;
			this.result.heightMeters = heightMeters;
			this.result.metersPerNorm = heightMeters / ankleToOverhead;
		}
	}

	/**
	 * Get status message for UI
	 */
	getStatusMessage(): string {
		switch (this.state) {
			case 'IDLE':
				return 'Ready to calibrate';
			case 'COUNTDOWN':
				return `Stand tall... ${this.countdownRemaining}`;
			case 'CAPTURING':
				return `Calibrating... (${this.samples.length}/${this.minSamples})`;
			case 'COMPLETE':
				return 'Calibration complete';
			case 'FAILED':
				return this.result?.error || 'Calibration failed';
			default:
				return '';
		}
	}
}
