# DNN Assignment Validator

A lightweight Python utility to perform **pre-validation** of the BITS Pilani Deep Neural Networks (DNN) Assignment notebook before submission.

The validator is intended to help students identify common structural issues that may cause problems during automated evaluation.

> **Disclaimer:** This is **not** the official BITS autograder. It is a best-effort validator created from the published assignment instructions and grading logic. Passing this validator does **not** guarantee full marks or identical results in the official evaluation.

---

## Features

The validator checks for:

### Pre-validation
- Notebook can be opened successfully
- BITS ID consistency (filename vs notebook)
- Notebook execution status
- Presence of execution errors

### Custom CNN
- Conv2D layers
- Global Average Pooling (GAP)
- Detects prohibited Flatten + Dense architecture (without GAP)
- Model compilation
- Training completion
- Accuracy, Precision, Recall and F1-score

### Transfer Learning
- Supported pretrained models (VGG16, VGG19, ResNet18, ResNet50)
- Frozen backbone
- GAP layer
- Training completion
- Performance metrics

### Training
- Initial and final loss validation
- Loss convergence

### Results
- JSON output structure
- Dataset information
- Analysis section
- General assignment structure

---

## Requirements

Python 3.9+

Install dependency:

```bash
pip install nbformat
```

---

## Usage

Clone the repository:

```bash
git clone https://github.com/RohitBansal18/DNN_Assignment_Validator.git
```

Run the validator:

```bash
python validate_assignment.py YOUR_NOTEBOOK.ipynb
```

Example:

```bash
python validate_assignment.py 2025AC05864_cnn_assignment.ipynb
```

---

## Example Output

```
============================================================
CNN ASSIGNMENT VALIDATOR
============================================================

Notebook opened successfully
Notebook executed
No execution errors

Custom CNN ............ PASS
Transfer Learning ..... PASS
Metrics ............... PASS
Analysis .............. PASS

Validation Complete
```

---

## Limitations

This validator **does not execute** your notebook.

It only inspects the saved `.ipynb` file and checks:

- notebook source code
- saved outputs
- JSON results
- assignment structure

If your notebook has not been executed and saved, the validator cannot verify missing outputs.

---

## Before Running

Ensure that:

- All notebook cells have been executed.
- The notebook has been saved after execution.
- Outputs (metrics, plots, JSON summary, etc.) are present.
- No execution errors remain.

---

## Contributing

Suggestions and improvements are welcome.

If you find a missing validation rule or discover behaviour that differs from the official assignment requirements, feel free to open an Issue or submit a Pull Request.

---

## Disclaimer

This project is an independent student utility and is **not affiliated with or endorsed by BITS Pilani**.

The official assignment evaluation is performed using the instructor's autograder. This validator should only be used as a pre-submission quality check.

---
### Result:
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