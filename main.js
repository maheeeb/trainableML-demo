// Copyright 2018 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import "@babel/polyfill";
import * as mobilenetModule from '@tensorflow-models/mobilenet';
import * as tf from '@tensorflow/tfjs';
import * as knnClassifier from '@tensorflow-models/knn-classifier';

// Number of classes to classify
const NUM_CLASSES = 2;
// Webcam Image size. Must be 227. 
const IMAGE_SIZE = 227;
// K value for KNN
const TOPK = 10;


class Main {
  constructor() {
    // Initiate variables
    this.training = -1; // -1 when no class is being trained
    this.videoPlaying = false;
    this.classNames = ['Class A', 'Class B'];
    this.classCards = [];
    this.trainButtons = [];
    this.sampleCounts = [];
    this.confidenceBars = [];
    this.confidenceTexts = [];
    this.statusIndicators = [];

    // Initiate deeplearn.js math and knn classifier objects
    this.bindPage();
    this.setupUI();
    this.setupWebcam();
  }

  setupUI() {
    // Create video element that will contain the webcam image
    this.video = document.createElement('video');
    this.video.setAttribute('autoplay', '');
    this.video.setAttribute('playsinline', '');
    this.video.style.width = IMAGE_SIZE + 'px';
    this.video.style.height = IMAGE_SIZE + 'px';
    this.video.style.borderRadius = '12px';

    // Add video element to webcam container
    const webcamContainer = document.querySelector('.webcam-container');
    webcamContainer.appendChild(this.video);

    // Create canvas for frame capture
    this.canvas = document.createElement('canvas');
    this.canvas.width = IMAGE_SIZE;
    this.canvas.height = IMAGE_SIZE;
    this.ctx = this.canvas.getContext('2d');

    // Initialize arrays for frame previews
    this.framePreviews = [];

    // Create training class cards
    const trainingClassesContainer = document.getElementById('training-classes');
    
    for (let i = 0; i < NUM_CLASSES; i++) {
      // Create class card
      const classCard = document.createElement('div');
      classCard.className = 'class-card';
      classCard.setAttribute('data-class', i);
      
      // Status indicator
      const statusIndicator = document.createElement('div');
      statusIndicator.className = 'status-indicator';
      classCard.appendChild(statusIndicator);
      this.statusIndicators.push(statusIndicator);

      // Class name input
      const classNameInput = document.createElement('input');
      classNameInput.type = 'text';
      classNameInput.className = 'class-name-input';
      classNameInput.value = this.classNames[i];
      classNameInput.placeholder = `Enter name for Class ${String.fromCharCode(65 + i)}`;
      classNameInput.addEventListener('input', (e) => {
        this.classNames[i] = e.target.value || `Class ${String.fromCharCode(65 + i)}`;
        // Update button text when name changes
        if (this.training !== i) {
          trainButton.innerHTML = `<i class="fas fa-plus"></i> Hold to Train "${this.classNames[i]}"`;
        }
      });
      classCard.appendChild(classNameInput);

      // Sample count
      const sampleCount = document.createElement('div');
      sampleCount.className = 'sample-count';
      sampleCount.textContent = '0 samples';
      this.sampleCounts.push(sampleCount);
      classCard.appendChild(sampleCount);

      // Training button
      const trainButton = document.createElement('button');
      trainButton.className = 'train-button';
      trainButton.innerHTML = `<i class="fas fa-plus"></i> Hold to Train "${this.classNames[i]}"`;
      
      // Frame capture area
      const frameCapture = document.createElement('div');
      frameCapture.className = 'frame-capture';
      
      const framePreview = document.createElement('canvas');
      framePreview.className = 'frame-preview';
      framePreview.width = 80;
      framePreview.height = 80;
      this.framePreviews.push(framePreview);
      
      const frameCaptureText = document.createElement('div');
      frameCaptureText.className = 'frame-capture-text';
      frameCaptureText.textContent = 'Hold button above to see training samples';
      
      frameCapture.appendChild(framePreview);
      frameCapture.appendChild(frameCaptureText);
      
      // Button event listeners
      const startTraining = () => {
        this.training = i;
        trainButton.classList.add('training');
        trainButton.innerHTML = `<i class="fas fa-camera"></i> Training "${this.classNames[i]}"... Release to Stop`;
        classCard.classList.add('training');
        this.statusIndicators[i].classList.add('training');
        framePreview.classList.add('visible');
        frameCaptureText.textContent = 'Capturing training samples...';
      };
      
      const stopTraining = () => {
        this.training = -1;
        trainButton.classList.remove('training');
        trainButton.innerHTML = `<i class="fas fa-plus"></i> Hold to Train "${this.classNames[i]}"`;
        classCard.classList.remove('training');
        this.statusIndicators[i].classList.remove('training');
        framePreview.classList.remove('visible');
        frameCaptureText.textContent = 'Hold button above to see training samples';
      };

      trainButton.addEventListener('mousedown', startTraining);
      trainButton.addEventListener('mouseup', stopTraining);
      trainButton.addEventListener('mouseleave', stopTraining);
      trainButton.addEventListener('touchstart', startTraining);
      trainButton.addEventListener('touchend', stopTraining);
      
      this.trainButtons.push(trainButton);
      classCard.appendChild(trainButton);
      classCard.appendChild(frameCapture);

      this.classCards.push(classCard);
      trainingClassesContainer.appendChild(classCard);
    }

    // Setup results section
    this.setupResultsSection();
  }

  setupResultsSection() {
    const confidenceChart = document.getElementById('confidence-chart');
    this.resultItems = [];
    this.resultBars = [];
    this.resultPercentages = [];

    for (let i = 0; i < NUM_CLASSES; i++) {
      const confidenceItem = document.createElement('div');
      confidenceItem.className = 'confidence-item';

      const label = document.createElement('div');
      label.className = 'confidence-label';
      label.textContent = this.classNames[i];

      const barContainer = document.createElement('div');
      barContainer.className = 'confidence-bar-container';

      const confidenceFill = document.createElement('div');
      confidenceFill.className = 'confidence-fill-result';
      barContainer.appendChild(confidenceFill);

      const percentage = document.createElement('div');
      percentage.className = 'confidence-percentage';
      percentage.textContent = '0%';

      confidenceItem.appendChild(label);
      confidenceItem.appendChild(barContainer);
      confidenceItem.appendChild(percentage);

      this.resultItems.push(confidenceItem);
      this.resultBars.push(confidenceFill);
      this.resultPercentages.push(percentage);

      confidenceChart.appendChild(confidenceItem);
    }

    // Main prediction display elements
    this.predictionClass = document.querySelector('.predicted-class');
    this.predictionConfidence = document.querySelector('.predicted-confidence');
  }

  setupWebcam() {
    const webcamStatus = document.getElementById('webcam-status');
    
    // Setup webcam
    navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      .then((stream) => {
        this.video.srcObject = stream;
        this.video.width = IMAGE_SIZE;
        this.video.height = IMAGE_SIZE;

        this.video.addEventListener('playing', () => {
          this.videoPlaying = true;
          webcamStatus.textContent = 'Camera ready - Start training!';
          webcamStatus.classList.remove('loading');
        });
        this.video.addEventListener('paused', () => this.videoPlaying = false);
      })
      .catch((error) => {
        webcamStatus.innerHTML = '<div class="error">Camera access denied. Please allow camera access and refresh the page.</div>';
        console.error('Error accessing webcam:', error);
      });
  }

  async bindPage() {
    this.knn = knnClassifier.create();
    this.mobilenet = await mobilenetModule.load();

    this.start();
  }

  start() {
    if (this.timer) {
      this.stop();
    }
    this.video.play();
    this.timer = requestAnimationFrame(this.animate.bind(this));
  }

  stop() {
    this.video.pause();
    cancelAnimationFrame(this.timer);
  }

  async animate() {
    if (this.videoPlaying) {
      // Get image data from video element
      const image = tf.fromPixels(this.video);

      let logits;
      // 'conv_preds' is the logits activation of MobileNet.
      const infer = () => this.mobilenet.infer(image, 'conv_preds');

      // Train class if one of the buttons is held down
      if (this.training != -1) {
        logits = infer();
        // Add current image to classifier
        this.knn.addExample(logits, this.training);
        
        // Capture and display current frame
        this.captureFrame(this.training);
        
        // Update sample count immediately
        const exampleCount = this.knn.getClassExampleCount();
        const count = exampleCount[this.training] || 0;
        this.sampleCounts[this.training].textContent = `${count} sample${count !== 1 ? 's' : ''}`;
        
        // Mark as trained if we have examples
        if (count > 0) {
          this.statusIndicators[this.training].classList.add('trained');
        }
      }

      const numClasses = this.knn.getNumClasses();
      if (numClasses > 0) {
        // If classes have been added run predict
        logits = infer();
        const res = await this.knn.predictClass(logits, TOPK);
        const exampleCount = this.knn.getClassExampleCount();

        // Update main prediction display
        const predictedClassName = this.classNames[res.classIndex];
        const maxConfidence = Math.max(...res.confidences) * 100;
        
        this.predictionClass.textContent = predictedClassName;
        this.predictionConfidence.textContent = `${maxConfidence.toFixed(1)}%`;

        // Update all classes in both training and results sections
        for (let i = 0; i < NUM_CLASSES; i++) {
          // Update sample counts for all classes
          const count = exampleCount[i] || 0;
          this.sampleCounts[i].textContent = `${count} sample${count !== 1 ? 's' : ''}`;
          
          // Update confidence display in results section
          const confidence = res.confidences[i] * 100;
          this.resultBars[i].style.width = `${confidence}%`;
          this.resultPercentages[i].textContent = `${confidence.toFixed(1)}%`;
          
          // Update result labels with current class names
          this.resultItems[i].querySelector('.confidence-label').textContent = this.classNames[i];
          
          // Highlight the predicted class in results
          if (res.classIndex === i) {
            this.resultItems[i].classList.add('active');
            this.classCards[i].classList.add('active');
          } else {
            this.resultItems[i].classList.remove('active');
            this.classCards[i].classList.remove('active');
          }
          
          // Mark status indicators
          if (count > 0) {
            this.statusIndicators[i].classList.add('trained');
          }
        }
      } else {
        // Reset all displays when no training data
        this.predictionClass.textContent = 'No prediction yet';
        this.predictionConfidence.textContent = '0%';
        
        for (let i = 0; i < NUM_CLASSES; i++) {
          this.classCards[i].classList.remove('active');
          this.resultItems[i].classList.remove('active');
          this.resultBars[i].style.width = '0%';
          this.resultPercentages[i].textContent = '0%';
          this.resultItems[i].querySelector('.confidence-label').textContent = this.classNames[i];
        }
      }

      // Dispose image when done
      image.dispose();
      if (logits != null) {
        logits.dispose();
      }
    }
    this.timer = requestAnimationFrame(this.animate.bind(this));
  }

  captureFrame(classIndex) {
    // Draw current video frame to canvas
    this.ctx.drawImage(this.video, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
    
    // Get the frame preview canvas for this class
    const previewCanvas = this.framePreviews[classIndex];
    const previewCtx = previewCanvas.getContext('2d');
    
    // Draw the captured frame to the preview canvas (smaller size)
    previewCtx.drawImage(this.canvas, 0, 0, previewCanvas.width, previewCanvas.height);
  }
}

window.addEventListener('load', () => new Main());