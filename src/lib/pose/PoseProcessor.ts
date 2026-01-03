/**
 * PoseProcessor - MediaPipe Pose Landmarker wrapper
 *
 * Provides real-time pose detection with:
 * - Landmark extraction for key body points
 * - Angle calculations for torso and arm
 * - Confidence scoring
 * - Optimized for mobile/battery
 */

import {
	PoseLandmarker,
	FilesetResolver,
	type PoseLandmarkerResult,
	type NormalizedLandmark
} from '@mediapipe/tasks-vision';

// MediaPipe pose landmark indices
const LANDMARK = {
	NOSE: 0,
	LEFT_SHOULDER: 11,
	RIGHT_SHOULDER: 12,
	LEFT_ELBOW: 13,
	RIGHT_ELBOW: 14,
	LEFT_WRIST: 15,
	RIGHT_WRIST: 16,
	LEFT_HIP: 23,
	RIGHT_HIP: 24,
	LEFT_ANKLE: 27,
	RIGHT_ANKLE: 28
} as const;

export interface ProcessedPose {
	// Key landmarks (normalized 0-1)
	nose: { x: number; y: number; z: number };
	leftShoulder: { x: number; y: number; z: number };
	rightShoulder: { x: number; y: number; z: number };
	leftElbow: { x: number; y: number; z: number };
	rightElbow: { x: number; y: number; z: number };
	leftWrist: { x: number; y: number; z: number };
	rightWrist: { x: number; y: number; z: number };
	leftHip: { x: number; y: number; z: number };
	rightHip: { x: number; y: number; z: number };
	leftAnkle: { x: number; y: number; z: number };
	rightAnkle: { x: number; y: number; z: number };

	// Derived metrics
	torsoAngle: number;      // Degrees from vertical (0 = upright)
	leftArmAngle: number;    // Degrees from vertical
	rightArmAngle: number;   // Degrees from vertical
	hipCenterY: number;      // Average hip Y
	shoulderCenterY: number; // Average shoulder Y

	// Confidence
	confidence: number;      // Overall pose confidence
	isVisible: boolean;      // Key landmarks visible

	// Raw result for debugging
	timestamp: number;
}

export interface PoseProcessorConfig {
	numPoses: number;
	minPoseDetectionConfidence: number;
	minPosePresenceConfidence: number;
	minTrackingConfidence: number;
	runningMode: 'IMAGE' | 'VIDEO';
}

const DEFAULT_CONFIG: PoseProcessorConfig = {
	numPoses: 1,
	minPoseDetectionConfidence: 0.5,
	minPosePresenceConfidence: 0.5,
	minTrackingConfidence: 0.5,
	runningMode: 'VIDEO'
};

export class PoseProcessor {
	private landmarker: PoseLandmarker | null = null;
	private isLoading: boolean = false;
	private config: PoseProcessorConfig;
	private lastResult: ProcessedPose | null = null;
	private lastInferenceTime: number = 0;

	constructor(config: Partial<PoseProcessorConfig> = {}) {
		this.config = { ...DEFAULT_CONFIG, ...config };
	}

	/**
	 * Initialize MediaPipe Pose Landmarker
	 */
	async initialize(): Promise<boolean> {
		if (this.landmarker) return true;
		if (this.isLoading) return false;

		this.isLoading = true;

		try {
			const vision = await FilesetResolver.forVisionTasks(
				'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
			);

			this.landmarker = await PoseLandmarker.createFromOptions(vision, {
				baseOptions: {
					modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
					delegate: 'GPU'
				},
				numPoses: this.config.numPoses,
				minPoseDetectionConfidence: this.config.minPoseDetectionConfidence,
				minPosePresenceConfidence: this.config.minPosePresenceConfidence,
				minTrackingConfidence: this.config.minTrackingConfidence,
				runningMode: this.config.runningMode
			});

			console.log('[PoseProcessor] MediaPipe Pose Landmarker initialized');
			this.isLoading = false;
			return true;
		} catch (error) {
			console.error('[PoseProcessor] Failed to initialize:', error);
			this.isLoading = false;
			return false;
		}
	}

	/**
	 * Check if processor is ready
	 */
	isReady(): boolean {
		return this.landmarker !== null;
	}

	/**
	 * Process a video frame
	 */
	process(videoElement: HTMLVideoElement, timestamp?: number): ProcessedPose | null {
		if (!this.landmarker) {
			console.warn('[PoseProcessor] Not initialized');
			return null;
		}

		const startTime = performance.now();
		const ts = timestamp ?? performance.now();

		try {
			const result = this.landmarker.detectForVideo(videoElement, ts);
			this.lastInferenceTime = performance.now() - startTime;

			if (!result.landmarks || result.landmarks.length === 0) {
				return null;
			}

			const processed = this.processResult(result, ts);
			this.lastResult = processed;
			return processed;
		} catch (error) {
			console.error('[PoseProcessor] Detection error:', error);
			return this.lastResult;
		}
	}

	/**
	 * Process raw MediaPipe result into our format
	 */
	private processResult(result: PoseLandmarkerResult, timestamp: number): ProcessedPose {
		const landmarks = result.landmarks[0];

		// Extract key landmarks
		const nose = this.getLandmark(landmarks, LANDMARK.NOSE);
		const leftShoulder = this.getLandmark(landmarks, LANDMARK.LEFT_SHOULDER);
		const rightShoulder = this.getLandmark(landmarks, LANDMARK.RIGHT_SHOULDER);
		const leftElbow = this.getLandmark(landmarks, LANDMARK.LEFT_ELBOW);
		const rightElbow = this.getLandmark(landmarks, LANDMARK.RIGHT_ELBOW);
		const leftWrist = this.getLandmark(landmarks, LANDMARK.LEFT_WRIST);
		const rightWrist = this.getLandmark(landmarks, LANDMARK.RIGHT_WRIST);
		const leftHip = this.getLandmark(landmarks, LANDMARK.LEFT_HIP);
		const rightHip = this.getLandmark(landmarks, LANDMARK.RIGHT_HIP);
		const leftAnkle = this.getLandmark(landmarks, LANDMARK.LEFT_ANKLE);
		const rightAnkle = this.getLandmark(landmarks, LANDMARK.RIGHT_ANKLE);

		// Calculate derived metrics
		const hipCenterY = (leftHip.y + rightHip.y) / 2;
		const shoulderCenterY = (leftShoulder.y + rightShoulder.y) / 2;
		const hipCenterX = (leftHip.x + rightHip.x) / 2;
		const shoulderCenterX = (leftShoulder.x + rightShoulder.x) / 2;

		// Torso angle (from vertical)
		const torsoAngle = this.calculateAngleFromVertical(
			hipCenterX, hipCenterY,
			shoulderCenterX, shoulderCenterY
		);

		// Arm angles
		const leftArmAngle = this.calculateAngleFromVertical(
			leftShoulder.x, leftShoulder.y,
			leftWrist.x, leftWrist.y
		);
		const rightArmAngle = this.calculateAngleFromVertical(
			rightShoulder.x, rightShoulder.y,
			rightWrist.x, rightWrist.y
		);

		// Calculate confidence from visibility
		const keyLandmarks = [nose, leftShoulder, rightShoulder, leftHip, rightHip, leftWrist, rightWrist];
		const avgVisibility = keyLandmarks.reduce((sum, l) => sum + (l.visibility || 0), 0) / keyLandmarks.length;

		return {
			nose,
			leftShoulder,
			rightShoulder,
			leftElbow,
			rightElbow,
			leftWrist,
			rightWrist,
			leftHip,
			rightHip,
			leftAnkle,
			rightAnkle,
			torsoAngle,
			leftArmAngle,
			rightArmAngle,
			hipCenterY,
			shoulderCenterY,
			confidence: avgVisibility,
			isVisible: avgVisibility > 0.5,
			timestamp
		};
	}

	private getLandmark(
		landmarks: NormalizedLandmark[],
		index: number
	): { x: number; y: number; z: number; visibility?: number } {
		const lm = landmarks[index];
		return {
			x: lm.x,
			y: lm.y,
			z: lm.z ?? 0,
			visibility: lm.visibility ?? 0
		};
	}

	/**
	 * Calculate angle from vertical (0 = pointing up)
	 */
	private calculateAngleFromVertical(
		x1: number, y1: number,
		x2: number, y2: number
	): number {
		const dx = x2 - x1;
		const dy = y2 - y1;

		// Angle from vertical (negative Y is up in screen coords)
		const angle = Math.atan2(dx, -dy) * (180 / Math.PI);
		return angle;
	}

	/**
	 * Get the dominant hand wrist (for single-arm snatch)
	 * Returns whichever wrist is higher (more likely holding bell)
	 */
	getDominantWrist(pose: ProcessedPose): { x: number; y: number; isLeft: boolean } {
		if (pose.leftWrist.y < pose.rightWrist.y) {
			return { x: pose.leftWrist.x, y: pose.leftWrist.y, isLeft: true };
		}
		return { x: pose.rightWrist.x, y: pose.rightWrist.y, isLeft: false };
	}

	/**
	 * Get last inference time in ms
	 */
	getLastInferenceTime(): number {
		return this.lastInferenceTime;
	}

	/**
	 * Get last processed pose
	 */
	getLastPose(): ProcessedPose | null {
		return this.lastResult;
	}

	/**
	 * Convert ProcessedPose to format needed by SnatchStateMachine
	 */
	toPoseData(pose: ProcessedPose): {
		wristY: number;
		wristX: number;
		shoulderY: number;
		shoulderX: number;
		hipY: number;
		hipX: number;
		ankleY: number;
		elbowY: number;
		elbowX: number;
		noseY: number;
		torsoAngle: number;
		armAngle: number;
	} {
		const dominantWrist = this.getDominantWrist(pose);
		const isLeft = dominantWrist.isLeft;

		return {
			wristY: dominantWrist.y,
			wristX: dominantWrist.x,
			shoulderY: isLeft ? pose.leftShoulder.y : pose.rightShoulder.y,
			shoulderX: isLeft ? pose.leftShoulder.x : pose.rightShoulder.x,
			hipY: pose.hipCenterY,
			hipX: (pose.leftHip.x + pose.rightHip.x) / 2,
			ankleY: isLeft ? pose.leftAnkle.y : pose.rightAnkle.y,
			elbowY: isLeft ? pose.leftElbow.y : pose.rightElbow.y,
			elbowX: isLeft ? pose.leftElbow.x : pose.rightElbow.x,
			noseY: pose.nose.y,
			torsoAngle: pose.torsoAngle,
			armAngle: isLeft ? pose.leftArmAngle : pose.rightArmAngle
		};
	}

	/**
	 * Convert to calibration pose format
	 */
	toCalibrationPose(pose: ProcessedPose): {
		ankleY: number;
		noseY: number;
		shoulderY: number;
		hipY: number;
		confidence: number;
	} {
		return {
			ankleY: (pose.leftAnkle.y + pose.rightAnkle.y) / 2,
			noseY: pose.nose.y,
			shoulderY: pose.shoulderCenterY,
			hipY: pose.hipCenterY,
			confidence: pose.confidence
		};
	}

	/**
	 * Dispose of resources
	 */
	async dispose(): Promise<void> {
		if (this.landmarker) {
			this.landmarker.close();
			this.landmarker = null;
		}
		this.lastResult = null;
	}
}
