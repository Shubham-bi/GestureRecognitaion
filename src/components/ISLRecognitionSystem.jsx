import React, { useEffect, useRef, useState } from 'react';
import { Hand, Download, Upload, Brain, Save, Play, Zap, Video } from 'lucide-react';
import * as tf from '@tensorflow/tfjs';

const ISLRecognitionSystem = () => {
    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const [isLoaded, setIsLoaded] = useState(false);
    const [detectedSign, setDetectedSign] = useState('');
    const [recognizedText, setRecognizedText] = useState('');
    const [confidence, setConfidence] = useState(0);
    const [isRecording, setIsRecording] = useState(false);
    const [recordedFrames, setRecordedFrames] = useState([]);
    const [recordLabel, setRecordLabel] = useState('');
    const [handCount, setHandCount] = useState(0);
    const [mode, setMode] = useState('rule');
    const [model, setModel] = useState(null);
    const [isTraining, setIsTraining] = useState(false);
    const [trainingProgress, setTrainingProgress] = useState(0);
    const [modelLabels, setModelLabels] = useState([]);
    const [fps, setFps] = useState(0);

    const handsRef = useRef(null);
    const poseRef = useRef(null);
    const [isSpeechEnabled, setIsSpeechEnabled] = useState(true);
    const speechSynthesisRef = useRef(null);
    const faceMeshRef = useRef(null);
    const lastSignRef = useRef('');
    const signBufferRef = useRef([]);
    const currentPoseLandmarksRef = useRef(null);
    const currentFaceLandmarksRef = useRef(null);
    const lastFrameTimeRef = useRef(Date.now());
    const frameCountRef = useRef(0);
    const animationFrameRef = useRef(null);

    useEffect(() => {
        loadMediaPipe();
        return () => cleanup();
    }, []);

    const loadMediaPipe = async () => {
        try {
            const scripts = [
                'https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js',
                'https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js',
                'https://cdn.jsdelivr.net/npm/@mediapipe/drawing_utils/drawing_utils.js',
                'https://cdn.jsdelivr.net/npm/@mediapipe/pose/pose.js',
                'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/face_mesh.js'
            ];

            for (const src of scripts) {
                const script = document.createElement('script');
                script.src = src;
                document.body.appendChild(script);
                await new Promise(resolve => script.onload = resolve);
            }

            await new Promise(resolve => setTimeout(resolve, 1000));
            initializeCamera();
        } catch (error) {
            console.error('MediaPipe loading error:', error);
        }
    };

    const initializeCamera = async () => {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: 'user',
                    width: { ideal: 1280 },
                    height: { ideal: 720 },
                    frameRate: { ideal: 30 }
                }
            });

            if (videoRef.current) {
                videoRef.current.srcObject = stream;
                videoRef.current.onloadedmetadata = () => {
                    videoRef.current.play();
                    setupMediaPipe();
                };
            }
        } catch (error) {
            console.error('Camera error:', error);
            alert('Camera access denied. Please allow camera access to use this application.');
        }
    };

    const setupMediaPipe = () => {
        if (!window.Hands || !window.Pose || !window.FaceMesh) {
            setTimeout(setupMediaPipe, 500);
            return;
        }

        // Optimized Hands configuration
        const hands = new window.Hands({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
        });

        hands.setOptions({
            maxNumHands: 2,
            modelComplexity: 0, // Reduced for performance
            minDetectionConfidence: 0.6,
            minTrackingConfidence: 0.6
        });

        hands.onResults(onHandResults);
        handsRef.current = hands;

        // Optimized Pose configuration
        const pose = new window.Pose({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`
        });

        pose.setOptions({
            modelComplexity: 0,
            smoothLandmarks: true,
            enableSegmentation: false,
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5
        });

        pose.onResults((results) => {
            currentPoseLandmarksRef.current = results.poseLandmarks;
        });
        poseRef.current = pose;

        // Optimized Face Mesh configuration
        const faceMesh = new window.FaceMesh({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`
        });

        faceMesh.setOptions({
            maxNumFaces: 1,
            refineLandmarks: false, // Disabled for performance
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5
        });

        faceMesh.onResults((results) => {
            currentFaceLandmarksRef.current = results.multiFaceLandmarks?.[0];
        });
        faceMeshRef.current = faceMesh;

        detectFrame();
        setIsLoaded(true);
    };

    const detectFrame = async () => {
        if (videoRef.current && handsRef.current && videoRef.current.readyState === 4) {
            // Calculate FPS
            frameCountRef.current++;
            const now = Date.now();
            if (now - lastFrameTimeRef.current >= 1000) {
                setFps(frameCountRef.current);
                frameCountRef.current = 0;
                lastFrameTimeRef.current = now;
            }

            // Process frames
            await handsRef.current.send({ image: videoRef.current });

            // Process pose and face less frequently for performance
            if (frameCountRef.current % 2 === 0) {
                if (poseRef.current) await poseRef.current.send({ image: videoRef.current });
                if (faceMeshRef.current) await faceMeshRef.current.send({ image: videoRef.current });
            }
        }
        animationFrameRef.current = requestAnimationFrame(detectFrame);
    };

    const onHandResults = (results) => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        canvas.width = videoRef.current.videoWidth;
        canvas.height = videoRef.current.videoHeight;

        ctx.save();
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Prepare frame data for JSON export
        const frameData = {
            pose_landmarks: currentPoseLandmarksRef.current || [],
            left_hand_landmarks: null,
            right_hand_landmarks: null,
            face_landmarks: currentFaceLandmarksRef.current || []
        };

        // Draw face landmarks (optimized - only key points)
        if (currentFaceLandmarksRef.current) {
            const faceLandmarks = currentFaceLandmarksRef.current;
            const keyFacePoints = [1, 13, 14, 61, 291, 152, 10];

            // Draw key face points
            ctx.fillStyle = '#00FFFF';
            ctx.strokeStyle = '#FFFFFF';
            ctx.lineWidth = 2;

            keyFacePoints.forEach(idx => {
                if (faceLandmarks[idx]) {
                    ctx.beginPath();
                    ctx.arc(
                        faceLandmarks[idx].x * canvas.width,
                        faceLandmarks[idx].y * canvas.height,
                        4, 0, 2 * Math.PI
                    );
                    ctx.fill();
                }
            });

            // Simplified mouth outline
            const mouthIndices = [61, 291, 13, 14];
            ctx.strokeStyle = '#00FFFF';
            ctx.lineWidth = 2;
            ctx.beginPath();
            mouthIndices.forEach((idx, i) => {
                if (faceLandmarks[idx]) {
                    const x = faceLandmarks[idx].x * canvas.width;
                    const y = faceLandmarks[idx].y * canvas.height;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
            });
            ctx.closePath();
            ctx.stroke();
        }

        if (results.multiHandLandmarks && results.multiHandedness) {
            setHandCount(results.multiHandLandmarks.length);

            // Identify and store left/right hands
            results.multiHandLandmarks.forEach((landmarks, index) => {
                const handedness = results.multiHandedness[index].label;

                // MediaPipe returns "Left" for right hand in mirror view
                if (handedness === 'Left') {
                    frameData.right_hand_landmarks = landmarks.map(lm => ({
                        x: lm.x,
                        y: lm.y,
                        z: lm.z || 0
                    }));
                } else {
                    frameData.left_hand_landmarks = landmarks.map(lm => ({
                        x: lm.x,
                        y: lm.y,
                        z: lm.z || 0
                    }));
                }

                // Optimized drawing
                drawConnectors(ctx, landmarks, window.HAND_CONNECTIONS, '#00FF00', 2);
                drawLandmarks(ctx, landmarks, '#FF0000', '#FFFFFF', 4);
            });

            // Record frame if recording is active
            if (isRecording && recordLabel) {
                setRecordedFrames(prev => [...prev, frameData]);
            }

            // Gesture recognition
            const normalized = results.multiHandLandmarks.map(normalize);
            let sign = null;
            let conf = 0;

            if (mode === 'rule') {
                sign = recognizeGestureRuleBased(
                    normalized,
                    currentPoseLandmarksRef.current,
                    currentFaceLandmarksRef.current
                );
                conf = sign ? 92 : 0;
            } else if (mode === 'ml' && model) {
                const prediction = predictGestureML(normalized[0]);
                if (prediction) {
                    sign = prediction.label;
                    conf = prediction.confidence * 100;
                }
            }

            if (sign && conf > 60) {
                signBufferRef.current.push(sign);
                if (signBufferRef.current.length > 5) signBufferRef.current.shift();

                const smoothed = smoothPrediction(signBufferRef.current);
                const speakText = (text) => {
                    if (!isSpeechEnabled || !text) return;

                    // Cancel any ongoing speech
                    if (speechSynthesisRef.current) {
                        window.speechSynthesis.cancel();
                    }

                    const utterance = new SpeechSynthesisUtterance(text);
                    utterance.lang = 'en-US';
                    utterance.rate = 0.9;
                    utterance.pitch = 1;
                    utterance.volume = 1;

                    speechSynthesisRef.current = utterance;
                    window.speechSynthesis.speak(utterance);
                };

                if (smoothed !== lastSignRef.current) {
                    setDetectedSign(smoothed);
                    setConfidence(conf);
                    lastSignRef.current = smoothed;

                    setTimeout(() => {
                        setRecognizedText(prev => {
                            const words = prev.trim().split(' ');
                            if (words[words.length - 1] !== smoothed) {
                                speakText(smoothed); // 🔊 ADD THIS LINE
                                return prev + smoothed + ' ';
                            }
                            return prev;
                        });
                    }, 200);
                }
            }
        } else {
            setHandCount(0);
        }

        ctx.restore();
    };

    const normalize = (landmarks) => {
        const base = landmarks[0];
        return landmarks.map(p => ({
            x: p.x - base.x,
            y: p.y - base.y,
            z: (p.z || 0) - (base.z || 0)
        }));
    };

    const landmarksToVector = (landmarks) => {
        return landmarks.flatMap(p => [p.x, p.y, p.z || 0]);
    };

    const recognizeGestureRuleBased = (hands, pose, face) => {
        if (!hands || hands.length === 0) return null;
        const lm = hands[0];

        // Face + hand gestures
        if (face) {
            if (handNearMouth(lm, face)) return 'EAT';
            if (handNearNose(lm, face)) return 'SMELL';
            if (handNearChin(lm, face) && isOpenPalm(lm)) return 'THINK';
        }

        // Two-hand gestures
        if (hands.length === 2) {
            if (isNamaste(hands)) return 'NAMASTE';
            if (isThankYou(hands)) return 'THANK_YOU';
        }

        // Single hand gestures
        if (isOpenPalm(lm)) return 'HELLO';
        if (isFist(lm)) return 'STOP';
        if (isA(lm)) return 'A';
        if (isB(lm)) return 'B';
        if (isC(lm)) return 'C';
        if (isL(lm)) return 'L';
        if (isV(lm)) return 'V';
        if (isOK(lm)) return 'OK';
        if (isThumbsUp(lm)) return 'GOOD';
        if (isPointingUp(lm)) return 'ONE';
        if (pose && handNearChest(lm, pose)) return 'PLEASE';

        return null;
    };

    const isOpenPalm = (lm) => lm[8].y < lm[6].y && lm[12].y < lm[10].y && lm[16].y < lm[14].y && lm[20].y < lm[18].y;
    const isFist = (lm) => lm[8].y > lm[6].y && lm[12].y > lm[10].y && lm[16].y > lm[14].y && lm[20].y > lm[18].y;
    const isPointingUp = (lm) => lm[8].y < lm[6].y && lm[12].y > lm[10].y && lm[16].y > lm[14].y;
    const isA = (lm) => isFist(lm) && lm[4].x > lm[3].x;
    const isB = (lm) => isOpenPalm(lm) && Math.abs(lm[8].x - lm[12].x) < 0.05;
    const isC = (lm) => lm[8].x < lm[5].x && lm[12].x < lm[9].x;
    const isL = (lm) => lm[8].y < lm[6].y && Math.abs(lm[4].x - lm[8].x) > 0.1 && lm[12].y > lm[10].y;
    const isV = (lm) => lm[8].y < lm[6].y && lm[12].y < lm[10].y && Math.abs(lm[8].x - lm[12].x) > 0.05 && lm[16].y > lm[14].y;
    const isOK = (lm) => distance(lm[4], lm[8]) < 0.05 && lm[12].y < lm[10].y;
    const isThumbsUp = (lm) => lm[4].y < lm[3].y && lm[8].y > lm[6].y;
    const isNamaste = (hands) => hands.length === 2 && Math.abs(hands[0][0].x - hands[1][0].x) < 0.15;
    const isThankYou = (hands) => hands.length === 2 && distance(hands[0][4], hands[1][4]) < 0.1;
    const handNearChest = (hand, pose) => pose && pose[11] && Math.abs(hand[0].y - pose[11].y) < 0.15;

    const handNearMouth = (hand, face) => {
        if (!face || !face[13]) return false;
        return Math.abs(hand[0].y - face[13].y) < 0.08 && Math.abs(hand[0].x - face[13].x) < 0.12;
    };

    const handNearNose = (hand, face) => {
        if (!face || !face[1]) return false;
        return Math.abs(hand[0].y - face[1].y) < 0.08 && Math.abs(hand[0].x - face[1].x) < 0.12;
    };

    const handNearChin = (hand, face) => {
        if (!face || !face[152]) return false;
        return Math.abs(hand[0].y - face[152].y) < 0.1 && Math.abs(hand[0].x - face[152].x) < 0.12;
    };

    const predictGestureML = (landmarks) => {
        if (!model || !landmarks) return null;
        try {
            const vector = landmarksToVector(landmarks);
            const input = tf.tensor2d([vector]);
            const prediction = model.predict(input);
            const probabilities = prediction.dataSync();
            const maxIndex = prediction.argMax(1).dataSync()[0];
            input.dispose();
            prediction.dispose();
            return { label: modelLabels[maxIndex], confidence: probabilities[maxIndex] };
        } catch (error) {
            console.error('Prediction error:', error);
            return null;
        }
    };

    const smoothPrediction = (buffer) => {
        if (buffer.length === 0) return null;
        const counts = {};
        buffer.forEach(item => counts[item] = (counts[item] || 0) + 1);
        return Object.keys(counts).reduce((a, b) => counts[a] > counts[b] ? a : b);
    };

    const downloadDataset = () => {
        if (recordedFrames.length === 0) {
            alert('No frames recorded!');
            return;
        }

        const exportData = {
            metadata: {
                label: recordLabel,
                totalFrames: recordedFrames.length,
                recordedAt: new Date().toISOString(),
                fps: fps
            },
            frames: recordedFrames.map(frame => ({
                pose_landmarks: frame.pose_landmarks.map(lm => ({
                    x: lm.x || 0,
                    y: lm.y || 0,
                    z: lm.z || 0
                })),
                left_hand_landmarks: frame.left_hand_landmarks || [],
                right_hand_landmarks: frame.right_hand_landmarks || []
            }))
        };

        const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `isl_${recordLabel}_${Date.now()}.json`;
        a.click();

        alert(`Exported ${recordedFrames.length} frames!`);
    };

    const loadDataset = (event) => {
        const file = event.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (e) => {
            try {
                const data = JSON.parse(e.target.result);
                if (data.frames && data.frames.length > 0) {
                    setRecordedFrames(data.frames);
                    setRecordLabel(data.metadata?.label || 'IMPORTED');
                    alert(`Loaded ${data.frames.length} frames!`);
                } else {
                    alert('Invalid dataset format');
                }
            } catch (error) {
                alert('Invalid JSON file');
            }
        };
        reader.readAsText(file);
    };

    const trainModel = async () => {
        if (recordedFrames.length < 10) {
            alert('Need at least 10 frames to train!');
            return;
        }

        setIsTraining(true);
        setTrainingProgress(0);

        try {
            // Extract features from frames (use first hand detected)
            const features = recordedFrames
                .filter(f => f.right_hand_landmarks || f.left_hand_landmarks)
                .map(f => {
                    const hand = f.right_hand_landmarks || f.left_hand_landmarks;
                    return hand.flatMap(lm => [lm.x, lm.y, lm.z]);
                });

            const labels = [recordLabel];
            setModelLabels(labels);

            const X = features;
            const Y = features.map(() => [1]); // Single class for now

            const xs = tf.tensor2d(X);
            const ys = tf.tensor2d(Y);

            const newModel = tf.sequential();
            newModel.add(tf.layers.dense({ inputShape: [63], units: 64, activation: 'relu' }));
            newModel.add(tf.layers.dropout({ rate: 0.2 }));
            newModel.add(tf.layers.dense({ units: 32, activation: 'relu' }));
            newModel.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

            newModel.compile({
                optimizer: tf.train.adam(0.001),
                loss: 'binaryCrossentropy',
                metrics: ['accuracy']
            });

            await newModel.fit(xs, ys, {
                epochs: 30,
                batchSize: 8,
                validationSplit: 0.2,
                callbacks: {
                    onEpochEnd: (epoch) => setTrainingProgress(((epoch + 1) / 30) * 100)
                }
            });

            xs.dispose();
            ys.dispose();

            setModel(newModel);
            setMode('ml');
            setIsTraining(false);
            setTrainingProgress(100);
            alert('Training complete!');
        } catch (error) {
            console.error('Training error:', error);
            alert('Training failed: ' + error.message);
            setIsTraining(false);
        }
    };

    const saveModel = async () => {
        if (!model) return;
        try {
            await model.save('downloads://isl-model');
            alert('Model saved successfully!');
        } catch (error) {
            console.error('Save error:', error);
            alert('Failed to save model');
        }
    };

    const distance = (p1, p2) => Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));

    const drawConnectors = (ctx, landmarks, connections, color, lineWidth) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        connections.forEach(([start, end]) => {
            ctx.beginPath();
            ctx.moveTo(landmarks[start].x * ctx.canvas.width, landmarks[start].y * ctx.canvas.height);
            ctx.lineTo(landmarks[end].x * ctx.canvas.width, landmarks[end].y * ctx.canvas.height);
            ctx.stroke();
        });
    };

    const drawLandmarks = (ctx, landmarks, fillColor, strokeColor, radius) => {
        ctx.fillStyle = fillColor;
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1;
        landmarks.forEach(lm => {
            ctx.beginPath();
            ctx.arc(lm.x * ctx.canvas.width, lm.y * ctx.canvas.height, radius, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
        });
    };

    const cleanup = () => {
        if (animationFrameRef.current) {
            cancelAnimationFrame(animationFrameRef.current);
        }
        if (videoRef.current?.srcObject) {
            videoRef.current.srcObject.getTracks().forEach(track => track.stop());
        }
        // Stop any ongoing speech
        if (speechSynthesisRef.current) {
            window.speechSynthesis.cancel();
        }
    };

    const handleRecordToggle = () => {
        if (isRecording) {
            setIsRecording(false);
            alert(`Recorded ${recordedFrames.length} frames for "${recordLabel}"`);
        } else {
            setRecordedFrames([]);
            setIsRecording(true);
        }
    };

    return (
        <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 text-white">
            <div className="bg-black/30 backdrop-blur-md border-b border-purple-500/30 p-4">
                <div className="max-w-7xl mx-auto flex items-center justify-between">
                    <div className="flex items-center gap-3">
                        <Hand className="w-8 h-8 text-purple-400" />
                        <div>
                            <h1 className="text-2xl font-bold bg-gradient-to-r from-purple-400 to-pink-400 bg-clip-text text-transparent">
                                Advanced ISL Recognition
                            </h1>
                            <p className="text-xs text-gray-400">Optimized Performance • Real-time Tracking</p>
                        </div>
                    </div>
                    <div className="flex items-center gap-4">
                        <div className="flex items-center gap-2 px-3 py-1 bg-black/40 rounded-lg">
                            <Video className="w-4 h-4 text-green-400" />
                            <span className="text-sm font-semibold">{fps} FPS</span>
                        </div>
                        <div className="flex items-center gap-2 px-3 py-1 bg-black/40 rounded-lg">
                            <Zap className={`w-4 h-4 ${mode === 'ml' ? 'text-yellow-400' : 'text-green-400'}`} />
                            <span className="text-sm font-semibold">{mode === 'ml' ? 'ML' : 'Rule'}</span>
                        </div>
                        <div className={`w-3 h-3 rounded-full ${isLoaded ? 'bg-green-500' : 'bg-red-500'} animate-pulse`} />
                    </div>
                </div>
            </div>

            <div className="max-w-7xl mx-auto p-4">
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                    <div className="lg:col-span-2">
                        <div className="relative bg-black rounded-xl overflow-hidden shadow-2xl border border-purple-500/30">
                            <video ref={videoRef} className="absolute inset-0 w-full h-full object-cover -scale-x-100" playsInline muted />
                            <canvas ref={canvasRef} className="relative w-full h-full -scale-x-100" style={{ aspectRatio: '16/9' }} />

                            <div className="absolute top-4 left-4 bg-black/60 backdrop-blur-sm rounded-lg p-3">
                                <div className="flex items-center gap-2 text-sm">
                                    <Hand className="w-4 h-4 text-purple-400" />
                                    <span>Hands: {handCount}</span>
                                </div>
                            </div>

                            {isRecording && (
                                <div className="absolute top-4 right-4 bg-red-500/80 backdrop-blur-sm rounded-lg px-3 py-2 flex items-center gap-2 animate-pulse">
                                    <div className="w-3 h-3 rounded-full bg-white" />
                                    <span className="text-sm font-bold">REC {recordedFrames.length}</span>
                                </div>
                            )}
                        </div>
                    </div>

                    <div className="space-y-4">
                        <div className="bg-gradient-to-br from-purple-900/50 to-pink-900/50 backdrop-blur-sm rounded-xl p-6 border border-purple-500/30">
                            <h3 className="text-lg font-semibold mb-4">Detection</h3>
                            <div className="space-y-3">
                                <div>
                                    <p className="text-xs text-gray-400 mb-1">Current Sign</p>
                                    <p className="text-3xl font-bold text-purple-300">{detectedSign || '---'}</p>
                                </div>
                                <div>
                                    <p className="text-xs text-gray-400 mb-1">Confidence</p>
                                    <div className="flex items-center gap-2">
                                        <div className="flex-1 bg-black/30 rounded-full h-2">
                                            <div className="bg-gradient-to-r from-purple-500 to-pink-500 h-full rounded-full transition-all"
                                                style={{ width: `${confidence}%` }} />
                                        </div>
                                        <span className="text-sm">{Math.round(confidence)}%</span>
                                    </div>
                                </div>
                            </div>
                        </div>

                        <div className="bg-gradient-to-br from-blue-900/50 to-purple-900/50 backdrop-blur-sm rounded-xl p-6 border border-blue-500/30">
                            <div className="flex items-center justify-between mb-4">
                                <h3 className="text-lg font-semibold">Output</h3>
                                <div className="flex gap-2">
                                    <button onClick={() => setIsSpeechEnabled(!isSpeechEnabled)}
                                        className={`text-xs px-3 py-1 rounded-lg transition-colors ${isSpeechEnabled
                                            ? 'bg-green-500/20 hover:bg-green-500/30 text-green-300'
                                            : 'bg-gray-500/20 hover:bg-gray-500/30 text-gray-400'
                                            }`}>
                                        {isSpeechEnabled ? '🔊 On' : '🔇 Off'}
                                    </button>
                                    <button onClick={() => setRecognizedText('')}
                                        className="text-xs px-3 py-1 bg-red-500/20 hover:bg-red-500/30 rounded-lg transition-colors">
                                        Clear
                                    </button>
                                </div>
                            </div>
                            <div className="bg-black/30 rounded-lg p-4 min-h-32 max-h-48 overflow-y-auto">
                                <p className="text-sm leading-relaxed">{recognizedText || 'Start signing...'}</p>
                            </div>
                        </div>
                        <button
                            onClick={() => speakText(recognizedText)}
                            disabled={!recognizedText}
                            className="w-full mt-2 px-4 py-2 bg-blue-500/20 hover:bg-blue-500/30 disabled:opacity-30 disabled:cursor-not-allowed rounded-lg text-sm transition-colors">
                            🔊 Speak All
                        </button>

                        <div className="bg-gradient-to-br from-yellow-900/50 to-orange-900/50 backdrop-blur-sm rounded-xl p-6 border border-yellow-500/30">
                            <h3 className="text-lg font-semibold mb-4">Mode</h3>
                            <div className="grid grid-cols-2 gap-2">
                                <button onClick={() => setMode('rule')}
                                    className={`px-4 py-3 rounded-lg font-semibold transition-all ${mode === 'rule' ? 'bg-green-500 text-white' : 'bg-black/30 hover:bg-black/50'}`}>
                                    Rule-Based
                                </button>
                                <button onClick={() => setMode('ml')} disabled={!model}
                                    className={`px-4 py-3 rounded-lg font-semibold transition-all ${mode === 'ml' ? 'bg-yellow-500 text-white' : 'bg-black/30 hover:bg-black/50'} disabled:opacity-30 disabled:cursor-not-allowed`}>
                                    <Brain className="w-4 h-4 inline mr-2" />
                                    ML Model
                                </button>
                            </div>
                        </div>

                        <div className="bg-gradient-to-br from-green-900/50 to-teal-900/50 backdrop-blur-sm rounded-xl p-6 border border-green-500/30">
                            <h3 className="text-lg font-semibold mb-4">Frame Recorder</h3>
                            <div className="space-y-3">
                                <input type="text" value={recordLabel}
                                    onChange={(e) => setRecordLabel(e.target.value.toUpperCase())}
                                    placeholder="Label (e.g., HELLO)"
                                    className="w-full px-4 py-2 bg-black/30 border border-green-500/30 rounded-lg focus:outline-none focus:ring-2 focus:ring-green-500 text-white placeholder-gray-400" />
                                <div className="flex gap-2">
                                    <button onClick={handleRecordToggle} disabled={!recordLabel}
                                        className={`flex-1 px-4 py-2 rounded-lg font-semibold transition-all ${isRecording ? 'bg-red-500 hover:bg-red-600' : 'bg-green-500 hover:bg-green-600'} disabled:opacity-50 disabled:cursor-not-allowed`}>
                                        {isRecording ? '⏹ Stop' : '⏺ Record'}
                                    </button>
                                    <button onClick={downloadDataset} disabled={recordedFrames.length === 0}
                                        className="px-4 py-2 bg-blue-500 hover:bg-blue-600 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-all">
                                        <Download className="w-5 h-5" />
                                    </button>
                                    <label className="px-4 py-2 bg-purple-500 hover:bg-purple-600 rounded-lg transition-all cursor-pointer flex items-center justify-center">
                                        <Upload className="w-5 h-5" />
                                        <input type="file" accept=".json" onChange={loadDataset} className="hidden" />
                                    </label>
                                </div>
                                <p className="text-xs text-gray-400 text-center">Frames: {recordedFrames.length}</p>
                            </div>
                        </div>

                        <div className="bg-gradient-to-br from-indigo-900/50 to-violet-900/50 backdrop-blur-sm rounded-xl p-6 border border-indigo-500/30">
                            <h3 className="text-lg font-semibold mb-4">ML Training</h3>
                            <div className="space-y-3">
                                {isTraining && (
                                    <div>
                                        <div className="flex items-center justify-between text-xs mb-1">
                                            <span>Training...</span>
                                            <span>{Math.round(trainingProgress)}%</span>
                                        </div>
                                        <div className="bg-black/30 rounded-full h-2">
                                            <div className="bg-gradient-to-r from-indigo-500 to-violet-500 h-full rounded-full transition-all"
                                                style={{ width: `${trainingProgress}%` }} />
                                        </div>
                                    </div>
                                )}
                                <div className="grid grid-cols-2 gap-2">
                                    <button onClick={trainModel} disabled={isTraining || recordedFrames.length < 10}
                                        className="px-4 py-2 bg-indigo-500 hover:bg-indigo-600 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg font-semibold transition-all">
                                        <Play className="w-4 h-4 inline mr-2" />
                                        Train
                                    </button>
                                    <button onClick={saveModel} disabled={!model}
                                        className="px-4 py-2 bg-violet-500 hover:bg-violet-600 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg font-semibold transition-all">
                                        <Save className="w-4 h-4 inline mr-2" />
                                        Save
                                    </button>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <div className="mt-6 bg-gradient-to-br from-indigo-900/30 to-purple-900/30 backdrop-blur-sm rounded-xl p-6 border border-indigo-500/30">
                    <h3 className="text-lg font-semibold mb-4">Supported Gestures (Rule-Based)</h3>
                    <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                        {['HELLO', 'STOP', 'A', 'B', 'C', 'L', 'V', 'OK', 'GOOD', 'ONE', 'NAMASTE', 'THANK_YOU', 'PLEASE', 'EAT', 'SMELL', 'THINK'].map(sign => (
                            <div key={sign} className={`px-4 py-2 rounded-lg text-center font-semibold transition-all ${detectedSign === sign ? 'bg-purple-500 scale-105 shadow-lg' : 'bg-black/30'}`}>
                                {sign}
                            </div>
                        ))}
                    </div>
                    <div className="mt-4 text-xs text-gray-400 text-center">
                        <p>✨ Optimized for smooth real-time tracking • Face + Hand combined gestures enabled</p>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default ISLRecognitionSystem;