## Zero-Shot Anomaly Detection with CLIP

This approach uses the **CLIP (Contrastive Language-Image Pre-training)** model in a **zero-shot** classification setting to perform **anomaly detection** on the MVTec AD dataset.

---

### 🚀 Approach

The core idea is to classify images from the MVTec dataset as either **"good"** or **"defective"** without any prior fine-tuning on the MVTec images.

1.  **Model Setup**:
    * The **`openai/clip-vit-large-patch14`** model and its corresponding processor are loaded using the Hugging Face `transformers` library.
    * The process utilizes the **GPU (`cuda`)** if available for accelerated inference; otherwise, it defaults to the **CPU (`cpu`)**.
2.  **Zero-Shot Classification**:
    * Two fixed **text prompts** are defined as potential labels for the images:
        * `"a photo of a good product"` (Index 0)
        * `"a photo of a defective product"` (Index 1)
    * For each image in the MVTec **`test`** set:
        * The image is processed along with the two text prompts.
        * CLIP computes the **similarity scores (logits)** between the image embedding and the text embeddings.
        * The prediction is the label (index 0 or 1) corresponding to the text prompt with the **highest similarity score** (after a softmax layer).
3.  **Data Evaluation**:
    * The code iterates through all product categories and defect types in the MVTec dataset, comparing the CLIP prediction to the true label ("good" or any defect type).
    * **Accuracy** is calculated for each product category and globally.
4.  **Output and Visualization**:
    * The **per-product results** (correct counts, total counts, and accuracy) are saved to a **`base_clip_mvtec_results.csv`** file.
    * A **bar plot** is generated using `pandas`, `matplotlib`, and `seaborn` to visualize the accuracy for each product, including a horizontal line for the overall average accuracy. The plot is saved as **`base_clip_mvtec_accuracy_plot.png`**.

---

### 📁 Prerequisites and Data Structure

* **Libraries**: `torch`, `transformers`, `Pillow (PIL)`, `tqdm`, `os`, `collections`, `csv`, `pandas`, `matplotlib`, `seaborn`.
* **Data Path**: The code assumes the MVTec AD dataset is located at the **`../datasets/mvtec`** path, following its standard directory structure (e.g., `../datasets/mvtec/<product>/test/<defect_type>/<image.png>`).

---

### 💡 Key Takeaway

This script demonstrates the power of **CLIP's multimodal embeddings** for **transfer learning** and anomaly detection, showing its ability to perform a classification task on a new domain with high-level semantic labels **without task-specific training**.