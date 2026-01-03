/**
 * BellDetector - RT-DETR ONNX model for kettlebell detection
 *
 * Uses ONNX Runtime Web for inference on kettlebell position.
 * Returns centroid coordinates with confidence score.
 * Optimized for battery with frame throttling.
 */

import * as ort from 'onnxruntime-web';

export interface BellDetection {
	x: number;          // normalized 0-1 (left to right)
	y: number;          // normalized 0-1 (top to bottom)
	confidence: number; // 0-1
	width: number;      // normalized box width
	height: number;     // normalized box height
	valid: boolean;     // detection passed threshold
}

interface RTDETROutput {
	boxes: Float32Array;   // [N, 4] format: cx, cy, w, h
	scores: Float32Array;  // [N]
	labels: Float32Array;  // [N] class indices
}

export class BellDetector {
	private session: ort.InferenceSession | null = null;
	private isLoading: boolean = false;
	private modelPath: string;

	// Detection settings
	private confidenceThreshold: number = 0.5;
	private inputWidth: number = 640;
	private inputHeight: number = 640;

	// Frame throttling for battery savings
	private frameCounter: number = 0;
	private throttleInterval: number = 3; // Process every N frames
	private lastDetection: BellDetection | null = null;

	// Performance tracking
	private lastInferenceTime: number = 0;

	constructor(modelPath: string = '/models/rtdetr_kettlebell.onnx') {
		this.modelPath = modelPath;
	}

	/**
	 * Initialize ONNX Runtime and load model
	 */
	async initialize(): Promise<boolean> {
		if (this.session) return true;
		if (this.isLoading) return false;

		this.isLoading = true;

		try {
			// Configure ONNX Runtime for WebGL (faster) with WASM fallback
			ort.env.wasm.numThreads = 1;
			ort.env.wasm.simd = true;

			// Try WebGL first, fallback to WASM
			const options: ort.InferenceSession.SessionOptions = {
				executionProviders: ['webgl', 'wasm'],
				graphOptimizationLevel: 'all'
			};

			this.session = await ort.InferenceSession.create(this.modelPath, options);
			console.log('[BellDetector] Model loaded successfully');
			console.log('[BellDetector] Input names:', this.session.inputNames);
			console.log('[BellDetector] Output names:', this.session.outputNames);

			this.isLoading = false;
			return true;
		} catch (error) {
			console.error('[BellDetector] Failed to load model:', error);
			this.isLoading = false;
			return false;
		}
	}

	/**
	 * Check if detector is ready
	 */
	isReady(): boolean {
		return this.session !== null;
	}

	/**
	 * Set confidence threshold
	 */
	setConfidenceThreshold(threshold: number): void {
		this.confidenceThreshold = Math.max(0, Math.min(1, threshold));
	}

	/**
	 * Set throttle interval (every N frames)
	 */
	setThrottleInterval(interval: number): void {
		this.throttleInterval = Math.max(1, interval);
	}

	/**
	 * Preprocess image for RT-DETR
	 * Resizes and normalizes to [1, 3, H, W] tensor
	 */
	private preprocessImage(imageData: ImageData): Float32Array {
		const { width, height, data } = imageData;

		// Create canvas for resizing
		const canvas = document.createElement('canvas');
		canvas.width = this.inputWidth;
		canvas.height = this.inputHeight;
		const ctx = canvas.getContext('2d')!;

		// Draw and resize
		const tempCanvas = document.createElement('canvas');
		tempCanvas.width = width;
		tempCanvas.height = height;
		const tempCtx = tempCanvas.getContext('2d')!;
		tempCtx.putImageData(imageData, 0, 0);

		ctx.drawImage(tempCanvas, 0, 0, width, height, 0, 0, this.inputWidth, this.inputHeight);
		const resizedData = ctx.getImageData(0, 0, this.inputWidth, this.inputHeight);

		// Convert to CHW format with normalization
		const inputTensor = new Float32Array(3 * this.inputWidth * this.inputHeight);
		const pixels = resizedData.data;
		const channelSize = this.inputWidth * this.inputHeight;

		// ImageNet normalization
		const mean = [0.485, 0.456, 0.406];
		const std = [0.229, 0.224, 0.225];

		for (let i = 0; i < channelSize; i++) {
			const pixelIdx = i * 4;
			// RGB channels normalized
			inputTensor[i] = (pixels[pixelIdx] / 255 - mean[0]) / std[0];                    // R
			inputTensor[channelSize + i] = (pixels[pixelIdx + 1] / 255 - mean[1]) / std[1];  // G
			inputTensor[2 * channelSize + i] = (pixels[pixelIdx + 2] / 255 - mean[2]) / std[2]; // B
		}

		return inputTensor;
	}

	/**
	 * Postprocess RT-DETR output
	 * Extracts best kettlebell detection
	 */
	private postprocess(outputs: RTDETROutput, originalWidth: number, originalHeight: number): BellDetection {
		const { boxes, scores, labels } = outputs;

		let bestIdx = -1;
		let bestScore = 0;

		// Find highest confidence kettlebell detection
		// Assuming class 0 is kettlebell (adjust if needed)
		const numDetections = scores.length;

		for (let i = 0; i < numDetections; i++) {
			if (scores[i] > bestScore && scores[i] > this.confidenceThreshold) {
				// In RT-DETR, labels may not be provided if single-class
				// Accept any high-confidence detection
				bestScore = scores[i];
				bestIdx = i;
			}
		}

		if (bestIdx === -1) {
			return {
				x: 0.5,
				y: 0.5,
				confidence: 0,
				width: 0,
				height: 0,
				valid: false
			};
		}

		// RT-DETR output format: [cx, cy, w, h] normalized 0-1
		const boxIdx = bestIdx * 4;
		const cx = boxes[boxIdx];
		const cy = boxes[boxIdx + 1];
		const w = boxes[boxIdx + 2];
		const h = boxes[boxIdx + 3];

		return {
			x: cx,  // Already normalized
			y: cy,
			confidence: bestScore,
			width: w,
			height: h,
			valid: true
		};
	}

	/**
	 * Run detection on video frame
	 * Returns cached result if throttled
	 */
	async detect(videoElement: HTMLVideoElement, forceRun: boolean = false): Promise<BellDetection | null> {
		if (!this.session) {
			console.warn('[BellDetector] Session not initialized');
			return null;
		}

		// Throttle check
		this.frameCounter++;
		if (!forceRun && this.frameCounter % this.throttleInterval !== 0) {
			return this.lastDetection;
		}

		try {
			const startTime = performance.now();

			// Capture frame from video
			const canvas = document.createElement('canvas');
			const width = videoElement.videoWidth;
			const height = videoElement.videoHeight;
			canvas.width = width;
			canvas.height = height;

			const ctx = canvas.getContext('2d')!;
			ctx.drawImage(videoElement, 0, 0);
			const imageData = ctx.getImageData(0, 0, width, height);

			// Preprocess
			const inputTensor = this.preprocessImage(imageData);

			// Create ONNX tensor
			const tensor = new ort.Tensor('float32', inputTensor, [1, 3, this.inputHeight, this.inputWidth]);

			// Run inference
			const feeds: Record<string, ort.Tensor> = {};
			feeds[this.session.inputNames[0]] = tensor;

			// Some RT-DETR models need orig_target_sizes
			if (this.session.inputNames.includes('orig_target_sizes')) {
				const sizes = new ort.Tensor('int64', BigInt64Array.from([BigInt(height), BigInt(width)]), [1, 2]);
				feeds['orig_target_sizes'] = sizes;
			}

			const results = await this.session.run(feeds);

			// Extract outputs - RT-DETR typically outputs 'boxes' and 'scores'
			let boxes: Float32Array;
			let scores: Float32Array;
			let labels: Float32Array;

			// Handle different output formats
			if (results['boxes']) {
				boxes = results['boxes'].data as Float32Array;
				scores = (results['scores']?.data || results['labels']?.data || new Float32Array(boxes.length / 4)) as Float32Array;
				labels = (results['labels']?.data || new Float32Array(scores.length)) as Float32Array;
			} else if (results['pred_boxes']) {
				boxes = results['pred_boxes'].data as Float32Array;
				scores = (results['pred_logits']?.data || new Float32Array(boxes.length / 4)) as Float32Array;
				labels = new Float32Array(scores.length);
			} else {
				// Fallback: try first two outputs
				const outputNames = Object.keys(results);
				boxes = results[outputNames[0]].data as Float32Array;
				scores = results[outputNames[1]]?.data as Float32Array || new Float32Array(boxes.length / 4);
				labels = new Float32Array(scores.length);
			}

			// Postprocess
			const detection = this.postprocess({ boxes, scores, labels }, width, height);

			this.lastInferenceTime = performance.now() - startTime;
			this.lastDetection = detection;

			return detection;
		} catch (error) {
			console.error('[BellDetector] Inference error:', error);
			return this.lastDetection;
		}
	}

	/**
	 * Run detection on ImageData directly
	 */
	async detectFromImageData(imageData: ImageData): Promise<BellDetection | null> {
		if (!this.session) return null;

		try {
			const inputTensor = this.preprocessImage(imageData);
			const tensor = new ort.Tensor('float32', inputTensor, [1, 3, this.inputHeight, this.inputWidth]);

			const feeds: Record<string, ort.Tensor> = {};
			feeds[this.session.inputNames[0]] = tensor;

			const results = await this.session.run(feeds);

			let boxes: Float32Array;
			let scores: Float32Array;

			if (results['boxes']) {
				boxes = results['boxes'].data as Float32Array;
				scores = results['scores']?.data as Float32Array || new Float32Array(boxes.length / 4);
			} else {
				const outputNames = Object.keys(results);
				boxes = results[outputNames[0]].data as Float32Array;
				scores = results[outputNames[1]]?.data as Float32Array || new Float32Array(boxes.length / 4);
			}

			return this.postprocess(
				{ boxes, scores, labels: new Float32Array(scores.length) },
				imageData.width,
				imageData.height
			);
		} catch (error) {
			console.error('[BellDetector] Detection error:', error);
			return null;
		}
	}

	/**
	 * Get last inference time in ms
	 */
	getLastInferenceTime(): number {
		return this.lastInferenceTime;
	}

	/**
	 * Get last cached detection
	 */
	getLastDetection(): BellDetection | null {
		return this.lastDetection;
	}

	/**
	 * Reset frame counter (call when pausing detection)
	 */
	resetThrottle(): void {
		this.frameCounter = 0;
		this.lastDetection = null;
	}

	/**
	 * Dispose of resources
	 */
	async dispose(): Promise<void> {
		if (this.session) {
			await this.session.release();
			this.session = null;
		}
		this.lastDetection = null;
	}
}
