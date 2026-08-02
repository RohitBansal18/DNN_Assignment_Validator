import os
import re
import json
import nbformat

# =====================================================================
# HELPER UTILITIES
# =====================================================================

def extract_numbers(text):
    """Extracts all integers from a given string."""
    return [int(s) for s in re.findall(r'\d+', text)]

def count_words(text):
    """Counts words in a block of text."""
    if not text:
        return 0
    return len(text.strip().split())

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
    Scans all cell outputs (and sources as fallback) to find and parse
    the comprehensive JSON block injected by the student.
    """
    for cell in notebook.cells:
        if cell.cell_type == 'code' and 'outputs' in cell:
            for output in cell.outputs:
                if output.output_type in ['stream', 'execute_result'] and 'text' in output:
                    text_content = output.text
                    json_match = re.search(r'\{.*\}', text_content, re.DOTALL)
                    if json_match:
                        try:
                            return json.loads(json_match.group(0))
                        except json.JSONDecodeError:
                            continue
                elif output.output_type in ['stream', 'execute_result'] and 'data' in output:
                    if 'text/plain' in output.data:
                        text_content = output.data['text/plain']
                        json_match = re.search(r'\{.*\}', text_content, re.DOTALL)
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
# PROGRAM 1: PRE-VALIDATION CHECK CNN (WITH HARD DATASET FAILURES)
# =====================================================================

def pre_validation_check_cnn(notebook_path, folder_name):
    """
    Performs critical sanity checks and strict dataset requirement validations.
    Returns: (pass/fail status, error_message, notebook_object_or_marks)
    """
    # 1. LOAD notebook
    if not os.path.exists(notebook_path):
        return False, "Error or corrupted notebook - cannot be opened", {"marks": 0}
    
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            notebook = nbformat.read(f, as_version=4)
    except Exception:
        return False, "Error or corrupted notebook - cannot be opened", {"marks": 0}

    # 2. MATCH BITS ID (Filename vs First Few Cells)
    filename = os.path.basename(notebook_path).upper()
    bits_id_match = re.search(r'\d{4}[A-Z0-9]+\d{3,5}[HGP]?', filename)
    bits_id_from_filename = bits_id_match.group(0) if bits_id_match else filename

    search_zone_pieces = []
    for i in range(min(3, len(notebook.cells))):
        search_zone_pieces.append(notebook.cells[i].source.upper())
        search_zone_pieces.append(str(notebook.cells[i].metadata).upper())
    
    combined_search_zone = " ".join(search_zone_pieces)
    
    normalized_zone = combined_search_zone.replace("-", "").replace("_", "").replace(" ", "")
    normalized_id = bits_id_from_filename.replace("-", "").replace("_", "").replace(" ", "")
    id_core_numbers = "".join(re.findall(r'\d+', bits_id_from_filename))

    if normalized_id not in normalized_zone and id_core_numbers not in normalized_zone:
        return False, f"Filename ID ({bits_id_from_filename}) does not match BITS ID inside notebook header cells", {"marks": 0}

    # 3. MATCH Student Name vs Folder Name
    if folder_name.lower() not in combined_search_zone.lower():
        return False, f"Folder name context '{folder_name}' does not match student name in notebook header cells", {"marks": 0}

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

    # -----------------------------------------------------------------
    # STRICT DATASET VALIDATIONS (CRITICAL REQUIREMENT ZERO MARKS RULES)
    # -----------------------------------------------------------------
    json_data = parse_embedded_json(notebook)
    if not json_data:
        return False, "AUTOMATIC ZERO: Mandatory structured JSON output block missing from runtime cell outputs", {"marks": 0}

    # Strict Check: Train/Test Split Enforcer
    train_test_ratio = json_data.get('train_test_ratio', '')
    if train_test_ratio not in ['90/10', '85/15']:
        return False, f"AUTOMATIC ZERO: Non-standard train/test split '{train_test_ratio}' used. Must be exactly 90/10 or 85/15.", {"marks": 0}

    # Strict Check: Minimum Samples Per Class Enforcer (Min 500)
    samples_per_class_info = str(json_data.get('samples_per_class', ''))
    extracted_nums = extract_numbers(samples_per_class_info)
    if extracted_nums and min(extracted_nums) < 500:
        return False, f"AUTOMATIC ZERO: Class contains {min(extracted_nums)} samples. Minimum required is 500 images per class.", {"marks": 0}

    # 6. PASS Verification
    return True, "Pre-validation successful", notebook


# =====================================================================
# PROGRAM 2: CNN STRICT GRADING SYSTEM
# =====================================================================

def cnn_strict_grading(validated_notebook):
    """
    Grades a validated notebook structure out of 20 possible marks.
    """
    total_marks = 0
    breakdown = {}
    comments = []
    
    source_code = extract_all_source_code(validated_notebook)
    json_data = parse_embedded_json(validated_notebook)
    
    # -----------------------------------------------------------------
    # SECTION 1: Custom CNN Architecture (5 marks)
    # -----------------------------------------------------------------
    custom_cnn_score = 0
    custom_cnn_data = json_data.get("custom_cnn", {})
        
    has_conv_layers = "Conv2D" in source_code or "nn.Conv2d" in source_code
    has_gap = (
        "GlobalAveragePooling2D" in source_code or 
        "AdaptiveAvgPool2d" in source_code or 
        "global_average_pool" in source_code or 
        custom_cnn_data.get('architecture', {}).get('has_global_average_pooling') is True
    )
    uses_flatten_dense = (
        ("Flatten" in source_code or "flatten" in source_code) and 
        ("Dense" in source_code or "Linear" in source_code) and 
        not has_gap
    )
    
    if has_conv_layers and has_gap and not uses_flatten_dense:
        custom_cnn_score += 2
    elif uses_flatten_dense:
        comments.append("Custom CNN uses Flatten+Dense instead of GAP (prohibited)")
    elif not has_gap:
        comments.append("Custom CNN missing Global Average Pooling layer")
    else:
        comments.append("Custom CNN architecture incomplete")
        
    framework = custom_cnn_data.get('framework', '').lower()
    properly_configured = False
    
    if framework in ['keras', 'tensorflow']:
        if "model.compile" in source_code or "compile(" in source_code:
            properly_configured = True
    elif framework == 'pytorch':
        if ("optimizer" in source_code or "optim." in source_code) and ("criterion" in source_code or "loss" in source_code):
            properly_configured = True
            
    if properly_configured:
        custom_cnn_score += 1
    else:
        comments.append("Custom CNN not properly compiled/configured")
        
    initial_loss = custom_cnn_data.get('initial_loss')
    final_loss = custom_cnn_data.get('final_loss')
    if initial_loss and final_loss and initial_loss > 0 and final_loss > 0:
        custom_cnn_score += 1
    else:
        comments.append("Custom CNN loss values missing or invalid")
        
    required_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metrics_found = sum(1 for m in required_metrics if custom_cnn_data.get(m) is not None and custom_cnn_data.get(m) != 0)
        
    if metrics_found == 4:
        custom_cnn_score += 1
    else:
        comments.append(f"Custom CNN metrics incomplete: {metrics_found}/4")
        
    breakdown['custom_cnn'] = custom_cnn_score
    total_marks += custom_cnn_score

    # -----------------------------------------------------------------
    # SECTION 2: Transfer Learning Model (5 marks)
    # -----------------------------------------------------------------
    tl_score = 0
    tl_data = json_data.get("transfer_learning", {})
    
    base_model = tl_data.get('base_model', '')
    valid_models = ['resnet18', 'resnet50', 'vgg16', 'vgg19']
    valid_base_model = any(model in base_model.lower() for model in valid_models) if base_model else False
    
    frozen_layers = tl_data.get('frozen_layers', 0)
    has_frozen_layers = isinstance(frozen_layers, (int, float)) and frozen_layers > 0
    
    if valid_base_model and has_frozen_layers:
        tl_score += 2
    elif not valid_base_model:
        comments.append(f"Invalid base model: {base_model}")
    elif not has_frozen_layers:
        comments.append("Transfer learning base layers not frozen")
    
    if tl_data.get('has_global_average_pooling') is True:
        tl_score += 1
    else:
        comments.append("Transfer learning model missing GAP layer")
        
    tl_initial_loss = tl_data.get('initial_loss')
    tl_final_loss = tl_data.get('final_loss')
    if tl_initial_loss and tl_final_loss and tl_initial_loss > 0 and tl_final_loss > 0:
        tl_score += 1
    else:
        comments.append("Transfer learning loss values missing or invalid")
        
    tl_metrics_found = sum(1 for m in required_metrics if tl_data.get(m) is not None and tl_data.get(m) != 0)
    if tl_metrics_found == 4:
        tl_score += 1
    else:
        comments.append(f"Transfer learning metrics incomplete: {tl_metrics_found}/4")
        
    breakdown['transfer_learning'] = tl_score
    total_marks += tl_score

    # -----------------------------------------------------------------
    # SECTION 3: Training Process & Loss Convergence (4 marks)
    # -----------------------------------------------------------------
    convergence_score = 0
    
    if initial_loss and final_loss and initial_loss > 0:
        if final_loss < initial_loss:
            reduction_pct = ((initial_loss - final_loss) / initial_loss) * 100
            if reduction_pct >= 50:
                convergence_score += 2
                comments.append(f"Custom CNN converged well: {reduction_pct:.1f}% reduction")
            elif reduction_pct >= 20:
                convergence_score += 1
                comments.append(f"Custom CNN partial convergence: {reduction_pct:.1f}%")
            else:
                comments.append(f"Custom CNN poor convergence: {reduction_pct:.1f}%")
        else:
            comments.append("Custom CNN loss did not decrease")
            
    if tl_initial_loss and tl_final_loss and tl_initial_loss > 0:
        if tl_final_loss < tl_initial_loss:
            reduction_pct = ((tl_initial_loss - tl_final_loss) / tl_initial_loss) * 100
            if reduction_pct >= 50:
                convergence_score += 2
                comments.append(f"Transfer learning converged well: {reduction_pct:.1f}% reduction")
            elif reduction_pct >= 20:
                convergence_score += 1
                comments.append(f"Transfer learning partial convergence: {reduction_pct:.1f}%")
            else:
                comments.append(f"Transfer learning poor convergence: {reduction_pct:.1f}%")
        else:
            comments.append("Transfer learning loss did not decrease")
        
    breakdown['training_process'] = convergence_score
    total_marks += convergence_score

    # -----------------------------------------------------------------
    # SECTION 4: Metrics Boundary Calculation (2 marks)
    # -----------------------------------------------------------------
    metrics_score = 0
    cnn_metrics_complete = True
    cnn_metrics_valid = True
    tl_metrics_complete = True
    tl_metrics_valid = True
    
    for metric in required_metrics:
        cnn_val = custom_cnn_data.get(metric)
        if cnn_val is None or cnn_val == 0:
            cnn_metrics_complete = False
        elif not (0 <= cnn_val <= 1):
            cnn_metrics_valid = False
            
        tl_val = tl_data.get(metric)
        if tl_val is None or tl_val == 0:
            tl_metrics_complete = False
        elif not (0 <= tl_val <= 1):
            tl_metrics_valid = False
            
    if cnn_metrics_complete and cnn_metrics_valid and tl_metrics_complete and tl_metrics_valid:
        metrics_score = 2
    elif (cnn_metrics_complete and cnn_metrics_valid) or (tl_metrics_complete and tl_metrics_valid):
        metrics_score = 1
        comments.append("Metrics incomplete or out of range [0, 1] for one model")
    else:
        comments.append("Metrics missing or invalid for both models")
        
    primary_metric = str(json_data.get('primary_metric', '')).lower()
    if primary_metric not in ['accuracy', 'precision', 'recall']:
        comments.append("Warning: Invalid primary metric specified")
        
    metric_justification = json_data.get('metric_justification', '')
    if not metric_justification or len(str(metric_justification).strip()) < 20:
        comments.append("Warning: Metric justification missing or too short")
        
    breakdown['metrics'] = metrics_score
    total_marks += metrics_score

    # -----------------------------------------------------------------
    # SECTION 5: Analysis Quality (2 marks)
    # -----------------------------------------------------------------
    analysis_score = 0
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
        'convergence', 'loss', 'advantage', 'disadvantage'
    ]
    
    topics_covered = sum(1 for topic in key_topics if topic in analysis_lower)
    if topics_covered >= 8:
        analysis_score = 2
    elif topics_covered >= 5:
        analysis_score = 1
        comments.append(f"Analysis covers some topics but could be deeper: {topics_covered} keywords")
    else:
        comments.append(f"Analysis lacks depth: only {topics_covered} key topics covered")
        
    breakdown['analysis'] = analysis_score
    total_marks += analysis_score

    # -----------------------------------------------------------------
    # SECTION 6: Code Structure (2 marks)
    # -----------------------------------------------------------------
    structure_score = 0
    has_cnn = ("Conv2D" in source_code or "nn.Conv2d" in source_code) and \
              ("GlobalAveragePooling" in source_code or "AdaptiveAvgPool" in source_code)
    has_transfer = ("ResNet" in source_code or "VGG" in source_code or "resnet" in source_code or "vgg" in source_code) and \
                   ("trainable" in source_code or "requires_grad" in source_code or "freeze" in source_code)
                   
    if has_cnn and has_transfer:
        structure_score += 1
        
    has_cnn_key = 'custom_cnn' in json_data
    has_tl_key = 'transfer_learning' in json_data
    has_dataset_info = 'dataset_name' in json_data
    
    if has_cnn_key and has_tl_key and has_dataset_info:
        structure_score += 1
        
    breakdown['code_structure'] = structure_score
    total_marks += structure_score

    # Informational check for extra metadata values
    n_classes = json_data.get('n_classes', 0)
    if isinstance(n_classes, str) and n_classes.isdigit():
        n_classes = int(n_classes)
    if isinstance(n_classes, (int, float)) and (n_classes < 2 or n_classes > 20):
        comments.append(f"Warning: Number of classes ({n_classes}) outside recommended range [2-20]")

    return total_marks, breakdown, comments


# =====================================================================
# INTEGRATION AND EXECUTION ENGINE
# =====================================================================

def evaluate_student_submission(notebook_path, folder_name):
    print(f"Starting Evaluation on: {os.path.basename(notebook_path)}")
    print("-" * 60)
    
    passed, message, result = pre_validation_check_cnn(notebook_path, folder_name)
    
    if not passed:
        print(f"❌ PRE-VALIDATION FAILED: {message}")
        return {
            "status": "FAIL",
            "error_message": message,
            "total_marks": 0,
            "breakdown": {},
            "comments": [message]
        }
        
    print("✅ Pre-validation Successful. Proceeding to Strict Grading...\n")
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
    if len(sys.argv) < 2:
        print("❌ Usage: python validate_assignment.py <notebook_path>")
        sys.exit(1)

    notebook_path = sys.argv[1]
    folder_name_to_check = "rohit" 
    evaluate_student_submission(notebook_path, folder_name_to_check)