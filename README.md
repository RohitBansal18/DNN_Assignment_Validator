# 🤖 BITS Pilani DNN Assignment Local Autograder & Validator

A lightweight Python evaluation script designed to perform **pre-validation checks** and **strict rubric-based grading** for the BITS Pilani Deep Neural Networks (AIMLCZG511) Assignment 2 (CNN for Image Classification).

This tool helps students test their Jupyter Notebook (`.ipynb`) locally against the assignment's official structural rules and autograder scoring logic before final submission to the LMS.

> ⚠️ **Disclaimer:** This utility is an independent student helper tool created using the published assignment guidelines (`CNN_Assignment_Instructions.pdf` and `CNN_assignment_algo.txt`). It is **not** an official BITS Pilani tool. Passing this validator does not guarantee identical marks in the official instructor evaluation.

---

## 📌 Features & Evaluation Rubric

The validator operates in **two isolated phases**:

### Phase 1: Pre-Validation Gatekeeper (Fail/Pass)
* **File & Metadata Integrity:** Verifies that the `.ipynb` file opens cleanly without corruption.
* **ID & Name Verification:** Matches the `<BITS_ID>` in your filename against the ID and student name stated in the notebook's header cells.
* **Execution Status:** Verifies that all code cells have been executed and saved with visible outputs.
* **Error Detection:** Ensures there are no active runtime exceptions or traceback errors in any cell output.

### Phase 2: Strict Rubric Grading (20 Marks Total)
1. **Custom CNN Architecture (5 Marks):**
   - Validates at least 2 `Conv2D` / `nn.Conv2d` layers.
   - Enforces **Global Average Pooling (GAP)**. 
   - 🛑 **Hard Zero Penalty:** Penalizes prohibited `Flatten + Dense` layers without GAP.
   - Validates compilation and non-zero loss/metric values.
2. **Transfer Learning Model (5 Marks):**
   - Validates base model selection (`VGG16`, `VGG19`, `ResNet18`, `ResNet50`).
   - Verifies frozen base layers and mandatory GAP classification head.
   - Verifies non-zero metrics tracking.
3. **Training & Convergence (4 Marks):**
   - Checks loss reduction percentages ($\ge 50\%$ drop for 2 marks, $\ge 20\%$ drop for 1 mark for each model).
4. **Metrics Calculation (2 Marks):**
   - Checks that all 4 required macro metrics (*Accuracy, Precision, Recall, F1-Score*) are present and within valid bounds $[0, 1]$.
   - Validates primary metric selection and justification length ($\ge 20$ chars).
5. **Analysis Quality (2 Marks):**
   - Evaluates key domain topic coverage (*overfitting, GAP, transfer learning, parameters, convergence, etc.*).
   - Enforces the 200-word guideline.
6. **Code Structure & JSON Output (2 Marks):**
   - Confirms proper framework model definitions and presence of the required `get_assignment_results()` JSON summary block.

---

## ⚡ Prerequisites

- **Python 3.9+**
- `nbformat` library (for parsing Jupyter notebook JSON structures)

Install dependencies:

```bash
pip install nbformat

🚀 How to Use
1. Clone the Repository
git clone [https://github.com/RohitBansal18/DNN_Assignment_Validator.git](https://github.com/RohitBansal18/DNN_Assignment_Validator.git)
cd DNN_Assignment_Validator

2. Run the Validator
Pass your notebook file path along with your Full Name (as registered on the LMS) to the script:
python validate_assignment.py <PATH_TO_NOTEBOOK> "<YOUR_NAME>"

Example Command:
python validate_assignment.py "./2025AC05864_cnn_assignment.ipynb" "Rohit Bansal"


📊 Sample Output
When executed successfully, the script prints a breakdown report detailing your score out of 20:
Starting Evaluation on: 2025AC05864_cnn_assignment.ipynb
------------------------------------------------------------
✅ Pre-validation Successful. Proceeding to Strict Grading...

 Grading Report Summary
Total Score: 19 / 20
Breakdown:
 - custom_cnn: 5 marks
 - transfer_learning: 5 marks
 - training_process: 3 marks
 - metrics: 2 marks
 - analysis: 2 marks
 - code_structure: 2 marks

Feedback Evaluation Notes:
 • Custom CNN converged well: 91.2% reduction
 • Transfer learning partial convergence: 45.2%


 🔍 Pre-Submission Checklist
Before uploading your final .ipynb file to the LMS:

Kernel Restart: Open your notebook in Jupyter/Colab/VS Code and select Kernel ➔ Restart & Run All.

Verify JSON Output: Confirm that the final cell printed the ASSIGNMENT RESULTS SUMMARY JSON payload cleanly.

Check Screenshot: Ensure your Google Colab / BITS Virtual Lab environment screenshot is present at the end of the notebook.

Do Not Clear Outputs: Save the notebook with all outputs intact!

Filename Check: Save as <BITS_ID>_cnn_assignment.ipynb (e.g., 2025AC05864_cnn_assignment.ipynb). Do NOT upload .zip or .py files.

🛠️ Limitations
Offline Static Inspection: This validator inspects the saved .ipynb file artifacts; it does not re-train your models or re-run code cells.

Output Dependency: If you clear your outputs before saving, the script will trigger a Pre-Validation Failure because it cannot evaluate cleared outputs.

🤝 Contributing
Forks, suggestions, and pull requests are welcome! If you notice any discrepancy between this tool and official assignment guidelines, feel free to open an issue.

📜 Disclaimer
This project is an independent student-built tool and is not affiliated with, maintained by, or endorsed by BITS Pilani.