import os
import re
import json
import nbformat

# =====================================================================
# HELPER UTILITIES (Strictly Derived)
# =====================================================================

def extract_numbers(text):
    """Extracts all integers from a given string."""
    if not text:
        return []
    return [int(s) for s in re.findall(r'\d+', str(text))]

def count_words(text):
    """Counts words in a block of text."""
    if not text:
        return 0
    return len(str(text).strip().split())

def extract_all_source_code(notebook):
    """Concatenates the source code from all code cells."""
    code_cells = []
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            code_cells.append(cell.source)
    return "\n".join(code_cells)

def extract_analysis_from_markdown(notebook):
    """Fallback to extract text from markdown cells for analysis checking."""
    markdown_text = []
    for cell in notebook.cells:
        if cell.cell_type == 'markdown':
            markdown_text.append(cell.source)
    return "\n".join(markdown_text)

def parse_embedded_json(notebook):
    """
    Scans cell outputs first, then cell sources as a fallback, 
    to locate and parse the structured JSON block.
    """
    for cell in notebook.cells:
        if cell.cell_type == 'code' and 'outputs' in cell:
            for output in cell.outputs:
                if output.output_type in ['stream', 'execute_result'] and 'text' in output:
                    json_match = re.search(r'\{.*\}', output.text, re.DOTALL)
                    if json_match:
                        try:
                            return json.loads(json_match.group(0))
                        except json.JSONDecodeError:
                            continue
                elif output.output_type in ['stream', 'execute_result'] and 'data' in output:
                    if 'text/plain' in output.data:
                        json_match = re.search(r'\{.*\}', output.data['text/plain'], re.DOTALL)
                        if json_match:
                            try:
                                return json.loads(json_match.group(0))
                            except json.JSONDecodeError:
                                continue
                                
    for cell in notebook.cells:
        json_match = re.search(r'\{.*\}', cell.source, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                continue
    return None

# =====================================================================
# ALGORITHM: PRE_VALIDATION_CHECK_CNN
# =====================================================================

def pre_validation_check_cnn(notebook_path, folder_name):
    """
    Executes structural pre-validation checks on the notebook.
    Returns: (pass/fail [True/False], error_message, notebook_object_or_marks_dict)
    """
    # 1. LOAD notebook from notebook_path
    if not os.path.exists(notebook_path):
        return False, "Error or corrupted notebook - cannot be opened", {"marks": 0}
    
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            notebook = nbformat.read(f, as_version=4)
    except Exception:
        return False, "Error or corrupted notebook - cannot be opened", {"marks": 0}

    # Extract all content from the first cell to look for BITS ID and Name safely
    first_cell_text = notebook.cells[0].source if len(notebook.cells) > 0 else ""
    first_cell_metadata = str(notebook.cells[0].metadata) if len(notebook.cells) > 0 else ""
    first_cell_combined = (first_cell_text + " " + first_cell_metadata).upper()
    
    # 2. EXTRACT bits_id_from_filename from notebook_path
    filename = os.path.basename(notebook_path).upper()
    bits_id_match = re.search(r'\d{4}[A-Z0-9]+\d{3,5}[HGP]?', filename)
    bits_id_from_filename = bits_id_match.group(0) if bits_id_match else filename
    
    # Extract bits_id_from_notebook from first cell metadata/content
    # (Matches what the user writes or normalized strings)
    normalized_zone = first_cell_combined.replace("-", "").replace("_", "").replace(" ", "")
    normalized_id = bits_id_from_filename.replace("-", "").replace("_", "").replace(" ", "")
    id_core_numbers = "".join(re.findall(r'\d+', bits_id_from_filename))

    if normalized_id not in normalized_zone and id_core_numbers not in normalized_zone:
        return False, "Filename does not match BITS ID inside notebook", {"marks": 0}

    # 3. EXTRACT student_name_from_notebook from first cell
    if folder_name.lower() not in first_cell_combined.lower():
        return False, "Folder name does not match student name in notebook", {"marks": 0}

    # 4. CHECK notebook execution status
    has_outputs = False
    all_empty = True
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            if 'outputs' in cell and len(cell.outputs) > 0:
                has_outputs = True
                for out in cell.outputs:
                    if out.output_type in ['stream', 'display_data', 'execute_result']:
                        all_empty = False
                        break
    if not has_outputs or all_empty:
        return False, "All outputs cleared - notebook not executed", {"marks": 0}

    # 5. CHECK for execution errors
    for cell in notebook.cells:
        if cell.cell_type == 'code' and 'outputs' in cell:
            for output in cell.outputs:
                if output.output_type == 'error' or 'traceback' in output:
                    return False, "Notebook contains execution errors", {"marks": 0}

    # 6. RETURN (PASS, "Pre-validation successful", proceed_to_grading=TRUE)
    return True, "Pre-validation successful", notebook


# =====================================================================
# ALGORITHM: CNN_STRICT_GRADING
# =====================================================================

def cnn_strict_grading(validated_notebook):
    """
    Evaluates and grades a structurally verified notebook submission out of 20 marks.
    Returns: (total_marks, breakdown, comments)
    """
    # Initialize: total_marks = 0, breakdown = {}, comments = []
    total_marks = 0
    breakdown = {}
    comments = []
    
    source_code = extract_all_source_code(validated_notebook)
    json_data = parse_embedded_json(validated_notebook)
    if json_data is None:
        json_data = {}

    # ============================================================
    # SECTION 1: Custom CNN Architecture (5 marks)
    # ============================================================
    score_s1 = 0
    
    # a) Extract JSON output from notebook
    if not json_data or 'custom_cnn' not in json_data:
        comments.append("No JSON output found")
        custom_cnn_data = {}
        score_s1 = 0
    else:
        custom_cnn_data = json_data.get("custom_cnn", {})
        if not isinstance(custom_cnn_data, dict):
            custom_cnn_data = {}

    if json_data and 'custom_cnn' in json_data:
        # b) Check architecture with GAP (2 marks)
        if "Conv2D" in source_code or "nn.Conv2d" in source_code:
            has_conv_layers = True
        else:
            has_conv_layers = False
            
        architecture_info = custom_cnn_data.get('architecture', {})
        architecture_gap = architecture_info.get('has_global_average_pooling') if isinstance(architecture_info, dict) else False

        if "GlobalAveragePooling2D" in source_code or "AdaptiveAvgPool2d" in source_code or \
           "global_average_pool" in source_code or architecture_gap is True:
            has_gap = True
        else:
            has_gap = False
            
        if ("Flatten" in source_code or "flatten" in source_code) and \
           ("Dense" in source_code or "Linear" in source_code) and \
           not has_gap:
            uses_flatten_dense = True
        else:
            uses_flatten_dense = False
            
        if has_conv_layers and has_gap and not uses_flatten_dense:
            score_s1 += 2
        elif uses_flatten_dense:
            comments.append("Custom CNN uses Flatten+Dense instead of GAP (prohibited)")
            score_s1 += 0
        elif not has_gap:
            comments.append("Custom CNN missing Global Average Pooling layer")
            score_s1 += 0
        else:
            comments.append("Custom CNN architecture incomplete")
            score_s1 += 0

        # c) Check model compilation/configuration (1 mark)
        framework = str(custom_cnn_data.get('framework', '')).lower()
        properly_configured = False
        
        if framework in ['keras', 'tensorflow']:
            if "model.compile" in source_code or "compile(" in source_code:
                properly_configured = True
        elif framework == 'pytorch':
            if ("optimizer" in source_code or "optim." in source_code) and \
               ("criterion" in source_code or "loss" in source_code):
                properly_configured = True
                
        if properly_configured:
            score_s1 += 1
        else:
            comments.append("Custom CNN not properly compiled/configured")

        # d) Check training completed (1 mark)
        initial_loss = custom_cnn_data.get('initial_loss')
        final_loss = custom_cnn_data.get('final_loss')
        
        try:
            if initial_loss is not None and final_loss is not None and \
               float(initial_loss) > 0 and float(final_loss) > 0:
                score_s1 += 1
            else:
                comments.append("Custom CNN loss values missing or invalid")
        except (ValueError, TypeError):
            comments.append("Custom CNN loss values missing or invalid")

        # e) Check metrics calculated (1 mark)
        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metrics_found = 0
        for metric in required_metrics:
            val = custom_cnn_data.get(metric)
            try:
                if val is not None and float(val) != 0:
                    metrics_found += 1
            except (ValueError, TypeError):
                continue
                
        if metrics_found == 4:
            score_s1 += 1
        else:
            comments.append(f"Custom CNN metrics incomplete: {metrics_found}/4")

    breakdown['custom_cnn'] = score_s1
    total_marks += score_s1

    # ============================================================
    # SECTION 2: Transfer Learning Model (5 marks)
    # ============================================================
    score_s2 = 0
    tl_data = json_data.get("transfer_learning", {})
    if not isinstance(tl_data, dict):
        tl_data = {}
        
    if json_data and 'transfer_learning' in json_data:
        # a) Check base model with frozen layers (2 marks)
        base_model = str(tl_data.get('base_model', ''))
        valid_models = ['resnet18', 'resnet50', 'vgg16', 'vgg19']
        
        valid_base_model = any(model in base_model.lower() for model in valid_models)
        
        frozen_layers = tl_data.get('frozen_layers', 0)
        try:
            has_frozen_layers = float(frozen_layers) > 0 if frozen_layers is not None else False
        except (ValueError, TypeError):
            has_frozen_layers = False
            
        if valid_base_model and has_frozen_layers:
            score_s2 += 2
        elif not valid_base_model:
            comments.append(f"Invalid base model: {base_model}")
        elif not has_frozen_layers:
            comments.append("Transfer learning base layers not frozen")
        else:
            comments.append("Transfer learning base model setup incomplete")

        # b) Check GAP + custom head (1 mark)
        if tl_data.get('has_global_average_pooling') is True:
            score_s2 += 1
        else:
            comments.append("Transfer learning model missing GAP layer")

        # c) Check training completed (1 mark)
        tl_initial_loss = tl_data.get('initial_loss')
        tl_final_loss = tl_data.get('final_loss')
        
        try:
            if tl_initial_loss is not None and tl_final_loss is not None and \
               float(tl_initial_loss) > 0 and float(tl_final_loss) > 0:
                score_s2 += 1
            else:
                comments.append("Transfer learning loss values missing or invalid")
        except (ValueError, TypeError):
            comments.append("Transfer learning loss values missing or invalid")

        # d) Check metrics calculated (1 mark)
        tl_metrics_found = 0
        for metric in required_metrics:
            val = tl_data.get(metric)
            try:
                if val is not None and float(val) != 0:
                    tl_metrics_found += 1
            except (ValueError, TypeError):
                continue
                
        if tl_metrics_found == 4:
            score_s2 += 1
        else:
            comments.append(f"Transfer learning metrics incomplete: {tl_metrics_found}/4")

    breakdown['transfer_learning'] = score_s2
    total_marks += score_s2

    # ============================================================
    # SECTION 3: Training Process (4 marks)
    # ============================================================
    score_s3 = 0
    
    # a) Custom CNN convergence (2 marks)
    cnn_initial = custom_cnn_data.get('initial_loss')
    cnn_final = custom_cnn_data.get('final_loss')
    
    try:
        if cnn_initial is not None and cnn_final is not None and float(cnn_initial) > 0:
            c_init, c_fin = float(cnn_initial), float(cnn_final)
            if c_fin < c_init:
                reduction_pct = ((c_init - c_fin) / c_init) * 100
                if reduction_pct >= 50:
                    score_s3 += 2
                    comments.append(f"Custom CNN converged well: {reduction_pct:.1f}% reduction")
                elif reduction_pct >= 20:
                    score_s3 += 1
                    comments.append(f"Custom CNN partial convergence: {reduction_pct:.1f}%")
                else:
                    comments.append(f"Custom CNN poor convergence: {reduction_pct:.1f}%")
            else:
                comments.append("Custom CNN loss did not decrease")
        else:
            comments.append("Custom CNN loss values invalid")
    except (ValueError, TypeError):
        comments.append("Custom CNN loss values invalid")

    # b) Transfer learning convergence (2 marks)
    tl_initial = tl_data.get('initial_loss')
    tl_final = tl_data.get('final_loss')
    
    try:
        if tl_initial is not None and tl_final is not None and float(tl_initial) > 0:
            t_init, t_fin = float(tl_initial), float(tl_final)
            if t_fin < t_init:
                reduction_pct = ((t_init - t_fin) / t_init) * 100
                if reduction_pct >= 50:
                    score_s3 += 2
                    comments.append(f"Transfer learning converged well: {reduction_pct:.1f}% reduction")
                elif reduction_pct >= 20:
                    score_s3 += 1
                    comments.append(f"Transfer learning partial convergence: {reduction_pct:.1f}%")
                else:
                    comments.append(f"Transfer learning poor convergence: {reduction_pct:.1f}%")
            else:
                comments.append("Transfer learning loss did not decrease")
        else:
            comments.append("Transfer learning loss values invalid")
    except (ValueError, TypeError):
        comments.append("Transfer learning loss values invalid")

    breakdown['training_process'] = score_s3
    total_marks += score_s3

    # ============================================================
    # SECTION 4: Metrics Calculation (2 marks)
    # ============================================================
    score_s4 = 0
    cnn_metrics_complete = True
    cnn_metrics_valid = True
    tl_metrics_complete = True
    tl_metrics_valid = True
    
    for metric in required_metrics:
        # Custom CNN evaluation
        cnn_val = custom_cnn_data.get(metric)
        try:
            if cnn_val is None or float(cnn_val) == 0:
                cnn_metrics_complete = False
            elif not (0 <= float(cnn_val) <= 1):
                cnn_metrics_valid = False
        except (ValueError, TypeError):
            cnn_metrics_complete = False
            cnn_metrics_valid = False
            
        # Transfer Learning evaluation
        tl_val = tl_data.get(metric)
        try:
            if tl_val is None or float(tl_val) == 0:
                tl_metrics_complete = False
            elif not (0 <= float(tl_val) <= 1):
                tl_metrics_valid = False
        except (ValueError, TypeError):
            tl_metrics_complete = False
            tl_metrics_valid = False
            
    if cnn_metrics_complete and cnn_metrics_valid and tl_metrics_complete and tl_metrics_valid:
        score_s4 = 2
    elif (cnn_metrics_complete and cnn_metrics_valid) or (tl_metrics_complete and tl_metrics_valid):
        score_s4 = 1
        if not cnn_metrics_complete or not tl_metrics_complete:
            comments.append("Metrics incomplete for one or both models")
        else:
            comments.append("Metrics out of valid range [0, 1] for one or both models")
    else:
        score_s4 = 0
        comments.append("Metrics missing or invalid for both models")
        
    primary_metric = str(json_data.get('primary_metric', '')).lower()
    if primary_metric not in ['accuracy', 'precision', 'recall']:
        comments.append("Warning: Invalid primary metric specified")
        
    metric_justification = str(json_data.get('metric_justification', ''))
    if not metric_justification or len(metric_justification.strip()) < 20:
        comments.append("Warning: Metric justification missing or too short")
        
    breakdown['metrics'] = score_s4
    total_marks += score_s4

    # ============================================================
    # SECTION 5: Analysis Quality (2 marks)
    # ============================================================
    score_s5 = 0
    analysis_text = json_data.get('analysis', '')
    if not analysis_text or len(str(analysis_text).strip()) < 50:
        analysis_text = extract_analysis_from_markdown(validated_notebook)
        
    word_count = count_words(analysis_text)
    if word_count > 200:
        comments.append(f"Warning: Analysis exceeds 200 words ({word_count} words)")
        
    analysis_lower = str(analysis_text).lower()
    key_topics = [
        'performance', 'accuracy', 'precision', 'recall', 'f1',
        'pre-training', 'pretrained', 'transfer',
        'gap', 'global average pooling', 'overfitting',
        'computational', 'parameters', 'training time', 'cost',
        'convergence', 'loss',
        'advantage', 'disadvantage', 'insight', 'learning'
    ]
    
    topics_covered = sum(1 for topic in key_topics if topic in analysis_lower)
    
    if topics_covered >= 8:
        score_s5 = 2
    elif topics_covered >= 5:
        score_s5 = 1
        comments.append(f"Analysis covers some topics but could be deeper: {topics_covered} keywords")
    else:
        score_s5 = 0
        comments.append(f"Analysis lacks depth: only {topics_covered} key topics covered")
        
    breakdown['analysis'] = score_s5
    total_marks += score_s5

    # ============================================================
    # SECTION 6: Code Structure (2 marks)
    # ============================================================
    score_s6 = 0
    
    has_cnn = ("Conv2D" in source_code or "nn.Conv2d" in source_code) and \
              ("GlobalAveragePooling" in source_code or "AdaptiveAvgPool" in source_code)
              
    has_transfer = ("ResNet" in source_code or "VGG" in source_code or "resnet" in source_code or "vgg" in source_code) and \
                   ("trainable" in source_code or "requires_grad" in source_code or "freeze" in source_code)
                   
    if has_cnn and has_transfer:
        score_s6 += 1
    else:
        comments.append("Model definitions incomplete")
        
    if json_data:
        has_cnn_key = 'custom_cnn' in json_data
        has_tl_key = 'transfer_learning' in json_data
        has_dataset_info = 'dataset_name' in json_data
        
        if has_cnn_key and has_tl_key and has_dataset_info:
            score_s6 += 1
        else:
            comments.append("JSON output structure incorrect or incomplete")
    else:
        comments.append("No JSON output found")
        
    breakdown['code_structure'] = score_s6
    total_marks += score_s6

    # ============================================================
    # DATASET VALIDATION (Additional checks, no marks deduction)
    # ============================================================
    train_test_ratio = json_data.get('train_test_ratio', '')
    if train_test_ratio not in ['90/10', '85/15']:
        comments.append(f"Warning: Train/test split {train_test_ratio} not standard (use 90/10 or 85/15)")
        
    samples_per_class_info = str(json_data.get('samples_per_class', ''))
    if "min:" in samples_per_class_info or "min" in samples_per_class_info.lower():
        numbers = extract_numbers(samples_per_class_info)
        if numbers and min(numbers) < 500:
            comments.append(f"Warning: Some classes may have < 500 images (minimum required)")
            
    n_classes = json_data.get('n_classes', 0)
    try:
        if n_classes is not None and (int(n_classes) < 2 or int(n_classes) > 20):
            comments.append(f"Warning: Number of classes ({n_classes}) outside recommended range [2-20]")
    except (ValueError, TypeError):
        pass

    # 8. RETURN (total_marks, breakdown, comments)
    return total_marks, breakdown, comments


# =====================================================================
# INTEGRATION ENGINE
# =====================================================================

def evaluate_student_submission(notebook_path, folder_name):
    print(f"Starting Evaluation on: {os.path.basename(notebook_path)}")
    print("-" * 60)
    
    # Run Algorithm: PRE_VALIDATION_CHECK_CNN
    passed, message, result = pre_validation_check_cnn(notebook_path, folder_name)
    
    if not passed:
        print(f"❌ PRE-VALIDATION FAILED: {message}")
        return {
            "status": "FAIL",
            "error_message": message,
            "total_marks": result.get("marks", 0) if isinstance(result, dict) else 0,
            "breakdown": {},
            "comments": [message]
        }
        
    print("✅ Pre-validation successful. Proceeding to grading...\n")
    
    # Run Algorithm: CNN_STRICT_GRADING
    total_marks, breakdown, comments = cnn_strict_grading(result)
    
    print(" Grading Report Summary")
    print(f"Total Score: {total_marks} / 20")
    print("Breakdown:")
    for key, val in breakdown.items():
        print(f" - {key}: {val} marks")
    print("\nFeedback Evaluation Notes:")
    for comment in comments:
        print(f" • {comment}")
        
    return {
        "status": "PASS",
        "total_marks": total_marks,
        "breakdown": breakdown,
        "comments": comments
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("❌ Usage: python validate_assignment.py <notebook_path> <student_folder_name>")
        sys.exit(1)

    notebook_path = sys.argv[1]
    folder_name_to_check = sys.argv[2]
    evaluate_student_submission(notebook_path, folder_name_to_check)