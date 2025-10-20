## CLIP-Based Industrial Anomaly Detection (IAD)

### Project Description

The repository details the fine-tuning of a **Contrastive Language-Image Pre-training (CLIP)** model for supervised training in **Industrial Anomaly Detection (IAD)**. This approach leverages CLIP’s powerful image-text embeddings to classify product quality, enabling the detection of defects even when only a limited number of “good” product examples are available. At inference, the model identifies anomalies by recognizing deviations from the learned "good" product distribution, effectively supporting **unsupervised-like anomaly detection in real-world manufacturing settings**.

---

## 🗺️ Overview and Approach

The core strategy involves leveraging the zero-shot capabilities of CLIP by fine-tuning the model to distinguish between product conditions based on simple text prompts. At inference, a product image is classified as 'Good' or 'Defective' by determining its cosine similarity to one of two text captions:

1.  **"a photo of a good product"**
2.  **"a photo of a defective product"**

The product is classified based on the text prompt that yields the highest similarity score with the image embedding.

### Fine-Tuning Strategy

A sequential, multi-stage fine-tuning approach is employed to first adapt the model to the industrial domain and then to a specific product line. Efficiency is maintained across all stages through the use of **Low-Rank Adaptation (LoRA)**.

1.  **Stage 1: Domain Adaptation**
    * **Goal:** To transfer general image-text understanding to the industrial inspection domain.
    * **Datasets:** A combination of the **Real-IAD** and **MVTec AD** datasets is used.
2.  **Stage 2: Product Adaptation**
    * **Goal:** To fine-tune the model for maximum accuracy on a target product within the manufacturing line.
    * **Dataset:** A small, specific dataset of the target product is utilized.

---

## 🏭 Manufacturing Constraints and Challenges Addressed

This solution is specifically designed to address common constraints encountered in real-world industrial settings:

1.  **Small Data Constraint:** The need for extensive, curated defective samples is minimized by requiring only a limited number of **'good' product images** for the final product-specific fine-tuning stage.
2.  **Unforeseen Defects:** Defects are often varied and unexpected. The model is trained to recognize the **'good' condition** (the distribution of acceptable products). Anomalies (defects) are subsequently detected by recognizing any significant **deviation** from this learned normal state, aligning with the principles of **Unsupervised Anomaly Detection (UAD)** within a fine-tuned framework.

---

## 📊 Expected Results and Performance

The primary goal is the detection of defects by comparing products to the learned good conditions. This demonstrates that even unexpected defects can be detected by training primarily on 'OK' images.

The project tracks the performance improvement across the three stages:

| Model Stage | Description | Accuracy |
| :--- | :--- | :--- |
| **Base CLIP** | Zero-Shot Performance | 57.57% |
| **Domain-Adapted CLIP** | Trained on Real-IAD + MVTec AD | *XX.XX%* |
| **Product-Adapted CLIP** | Final LoRA Fine-Tuning | **YY.YY%** |

---

## 🛠️ Implementation Details (WIP)

The following steps are currently in progress or planned:

* **Data Handling:** Implementation of robust batch processing and use of PyTorch’s `Dataset` and `DataLoader` classes for efficient data loading and memory management is required.
* **Training:** Development of the training scripts for both the **Domain-Adapted CLIP** and the **Product-Adapted CLIP**, utilizing LoRA, is underway.

---

## 📚 Scientific References

This work builds upon the following foundational and contemporary research:

| Title | Authors/Source | Focus |
| :--- | :--- | :--- |
| **Learning Transferable Visual Models From Natural Language Supervision** | *Radford et al. (OpenAI)* | The foundational CLIP model and architecture. |
| **LORA: LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS** | *Hu et al.* | The efficient fine-tuning method used. |
| **The MVTec Anomaly Detection Dataset...** | *Bergmann et al.* | Source dataset for domain + product adaptation. |
| **Real-IAD: A Real-World Multi-View Dataset...** | *Lu et al.* | Source dataset for domain adaptation. |
| **Fully Fine-tuned CLIP Models are Efficient Few-Shot Learners** | *Li et al.* | Contextual support for the fine-tuning strategy. |
| **Anomaly Detection for Industrial Applications...** | *Vasilakis et al.* | Provides context on IAD challenges and solutions. |