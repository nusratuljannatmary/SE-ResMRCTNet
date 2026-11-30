# SE-ResMRCTNet for EEG Workload Detection: Design, Deployment, and Latency Evaluation on Raspberry Pi

<p align="justify">
Detecting cognitive workload during arithmetic tasks provides valuable insights into how the brain processes incoming stimuli. Electroencephalography (EEG) offers a non-invasive means of assessing cognitive workload; however, accurate classification remains challenging and often depends on extensive preprocessing and handcrafted feature extraction. Although recent deep learning approaches have achieved promising performance, deploying these models efficiently on resource-constrained edge devices remains a significant challenge. This paper proposes SE-ResMRCTNet, a compact end-to-end architecture for EEG-based cognitive workload detection that emphasizes computational efficiency and edge deployment. The proposed network extracts short- and mid-range temporal patterns directly from raw EEG signals using multi-resolution convolutions, adaptively recalibrates feature representations through Squeeze-and-Excitation modules, and captures long-range temporal dependencies using a lightweight residual Transformer encoder followed by a residual multilayer perceptron classification head. By integrating local inductive biases with global temporal modeling, the architecture achieves high performance with low computational complexity. Using an epoch-level intra-subject protocol, SE-ResMRCTNet achieves 95.83% accuracy, 91.67% sensitivity, and 100% specificity on the STEW dataset and 96.13% accuracy, 92.11% sensitivity, and 97.44% specificity on the EEGMAT dataset. In the stricter subject-independent LOSO evaluation, SE-ResMRCTNet achieves recording-level accuracies of 86.46% on STEW and 75.00% on EEGMAT. The model requires only 47.05 K parameters (183.79 KB) and 1.140 GFLOPs on STEW, and 57.80 K parameters (225.78 KB) and 1.271 GFLOPs on EEGMAT, demonstrating an excellent trade-off between classification performance and computational efficiency. Deployment on a Raspberry Pi 3B+ preserved identical classification performance, with TensorFlow Lite model sizes below 250 KB for both datasets, confirming the model's suitability for real-time cognitive workload monitoring on resource-constrained edge devices.
</p>

<br>

*For any queries, feel free to contact us.*

**Contact author:**  
Dr. Mohammod Abdul Motin  
*Associate Professor*  
Dept. of EEE, RUET, Rajshahi, 6204, Bangladesh  
E-mail: [m.a.motin@ieee.org](mailto:m.a.motin@ieee.org)
