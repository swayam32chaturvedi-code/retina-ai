# Viva questions and answers (based on this project's real results)

**1. What is diabetic retinopathy?** Damage to the tiny blood vessels of the retina caused by long-term high blood sugar. It can progress from no signs to new fragile vessels that bleed and can cause blindness. Early stages usually have no symptoms.

**2. What are the five classes?** No DR, Mild, Moderate, Severe, Proliferative DR (labels 0 to 4 in APTOS).

**3. Why transfer learning and EfficientNetB0?** Only 3,504 images is small for training from scratch. A network pretrained on ImageNet already knows edges and textures. EfficientNetB0 is small enough to train on a free Colab GPU and run on a laptop CPU.

**4. Why two training stages?** First only the new classifier head is trained (backbone frozen, BatchNorm kept fixed) so random head weights do not damage pretrained features. Then the whole network is fine-tuned at a lower learning rate.

**5. How did you handle class imbalance?** The classes are very uneven (No DR is about 51%, Severe about 5%). I used a class-weighted loss with square-root inverse frequency weights, plus augmentation. It helps but does not fix Severe.

**6. Why is accuracy misleading here?** A model that always said "No DR" would already score about 51%. So I report macro F1, per-class sensitivity and quadratic weighted kappa too.

**7. What is quadratic weighted kappa and why use it?** It measures agreement beyond chance and penalises errors by the squared distance between grades, so predicting Moderate for Severe costs less than predicting No DR for Severe. It was the competition metric for APTOS. Mine is 0.906.

**8. What is the difference between precision, sensitivity (recall) and F1?** Precision: of the images I called X, how many truly were X. Sensitivity: of the true X images, how many I found. F1 is their harmonic mean. For screening, sensitivity matters most because a missed case is costly.

**9. Why is Severe the weakest class?** Only 177 images in the dataset and 27 in the test set. It is visually close to Moderate and Proliferative. The model found 10 of 27 (37%). With so few test images this number is also uncertain.

**10. How did you avoid data leakage?** I removed exact duplicate images (158) before splitting, split once with a fixed seed, stratified by class, tuned and chose the checkpoint on the validation set only, and ran the test set once at the end. A remaining risk: APTOS has no patient IDs, so one patient's two eyes could land in different splits, and near-duplicates remain.

**11. How do you prevent overfitting?** Augmentation (flips, rotation, brightness and contrast), weight decay, early stopping with patience 5, and keeping the checkpoint with the best validation kappa.

**12. What preprocessing did you use and why?** Crop the black border, resize to 224 px, then subtract a blurred copy to enhance local contrast so vessels and lesions stand out. The same function is used in training and in the app.

**13. What is Grad-CAM?** It takes the gradients of the predicted class with respect to the last convolutional feature maps, averages them into channel weights, and builds a weighted heatmap. Warm areas influenced the prediction most. It shows attention, not proof of a lesion.

**14. How do you read the confusion matrix?** Rows are true grades and columns predicted grades. The diagonal is correct. Most of my errors are next to the diagonal (one grade off), which is why kappa is high while macro F1 is lower.

**15. Can this be used clinically?** No. It has one dataset, no external validation, low resolution, weak rare-class performance and no regulatory approval. It is an educational tool.

**16. Do the patient details change the prediction?** No. The model sees only the retinal image. The blood sugar, age and conditions are used for the explanatory report (for example, describing a reading as normal or in the diabetic range using standard thresholds) and are not model inputs.

**17. Where is patient data stored?** Only in the browser's localStorage on that computer. There is no server database, so it is not secure medical record storage. I used made-up data for demos.

**18. How does the app work end to end?** The browser sends the image to a FastAPI server. The server preprocesses it, runs EfficientNetB0 on CPU, computes Grad-CAM, and returns the probabilities and heatmap as JSON, which the page displays.

**19. What would you improve?** Higher resolution (512 px or more), ordinal regression or ensembles, patient-level splits with more data (for example EyePACS), probability calibration, external validation, and a proper secure database with login.

**20. What are the limitations you want to state?** Rare classes are weak; possible patient overlap between splits; one dataset; 224 px input; heatmaps are not lesion proof; general educational report text.
