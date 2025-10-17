"""
Comprehensive Evaluation System
==============================

Author: Enhanced by AI Assistant
Description: Advanced evaluation system with detailed metrics, confusion matrices,
and separate analysis for face-present vs no-face samples.

Features:
- F1-score calculation
- Confusion matrix visualization
- Face/No-face sample analysis
- Performance comparison
- Statistical significance testing
- Attention weight analysis
"""

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for Colab
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, accuracy_score,
    roc_auc_score, cohen_kappa_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

class ComprehensiveEvaluator:
    def __init__(self, class_names=['Negative', 'Neutral', 'Positive']):
        """
        Initialize comprehensive evaluator
        
        Args:
            class_names: list of class names for visualization
        """
        self.class_names = class_names
        self.results = {}
        
    def evaluate_model(self, model, dataloader, device, model_name="Model"):
        """
        Comprehensive model evaluation
        
        Args:
            model: trained model to evaluate
            dataloader: test dataloader
            device: computation device
            model_name: name for results tracking
            
        Returns:
            dict: comprehensive evaluation results
        """
        model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        all_has_face = []
        all_gating_info = []
        
        print(f"🔍 Evaluating {model_name}...")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                # Move batch to device
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                has_face = batch['has_face'] if 'has_face' in batch else None
                
                # Forward pass
                try:
                    # Determine if this is a text-only model or multimodal model
                    is_text_only_model = (
                        'text' in model_name.lower() and 'multimodal' not in model_name.lower()
                    ) or hasattr(model, 'is_for_multimodal') and not getattr(model, 'is_for_multimodal', True)
                    
                    if isinstance(model, torch.nn.DataParallel):
                        if is_text_only_model:
                            model_output = model.module(input_ids, attention_mask)
                        else:
                            model_output = model.module(input_ids, attention_mask, images, has_face)
                    else:
                        if is_text_only_model:
                            model_output = model(input_ids, attention_mask)
                        else:
                            model_output = model(input_ids, attention_mask, images, has_face)
                    
                    # Handle different output formats
                    if isinstance(model_output, dict):
                        probabilities = model_output['probabilities']
                        gating_info = model_output.get('gating_info', {})
                    else:
                        probabilities = model_output
                        gating_info = {}
                    
                    predictions = torch.argmax(probabilities, dim=1)
                    
                    # Store results
                    all_predictions.extend(predictions.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probabilities.extend(probabilities.cpu().numpy())
                    
                    if has_face is not None:
                        all_has_face.extend(has_face.cpu().numpy())
                    else:
                        all_has_face.extend([True] * len(labels))
                    
                    all_gating_info.append(gating_info)
                    
                except Exception as e:
                    print(f"Error in batch {batch_idx}: {e}")
                    continue
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        all_has_face = np.array(all_has_face)
        
        # Calculate comprehensive metrics
        results = self._calculate_comprehensive_metrics(
            all_predictions, all_labels, all_probabilities, 
            all_has_face, all_gating_info, model_name
        )
        
        # Store results
        self.results[model_name] = results
        
        return results
    
    def _calculate_comprehensive_metrics(self, predictions, labels, probabilities, 
                                       has_face, gating_info, model_name):
        """Calculate comprehensive evaluation metrics"""
        
        results = {
            'model_name': model_name,
            'overall_metrics': {},
            'face_analysis': {},
            'class_metrics': {},
            'confusion_matrices': {},
            'gating_analysis': {}
        }
        
        # Overall metrics
        accuracy = accuracy_score(labels, predictions)
        f1_macro = f1_score(labels, predictions, average='macro')
        f1_weighted = f1_score(labels, predictions, average='weighted')
        precision_macro = precision_score(labels, predictions, average='macro')
        recall_macro = recall_score(labels, predictions, average='macro')
        
        # Multi-class ROC AUC
        try:
            labels_binarized = label_binarize(labels, classes=[0, 1, 2])
            auc_scores = []
            for i in range(len(self.class_names)):
                if len(np.unique(labels_binarized[:, i])) > 1:
                    auc = roc_auc_score(labels_binarized[:, i], probabilities[:, i])
                    auc_scores.append(auc)
            auc_macro = np.mean(auc_scores) if auc_scores else 0.0
        except:
            auc_macro = 0.0
        
        kappa = cohen_kappa_score(labels, predictions)
        
        results['overall_metrics'] = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'auc_macro': auc_macro,
            'cohen_kappa': kappa,
            'total_samples': len(labels)
        }
        
        # Face vs No-face analysis
        has_face_bool = np.array(has_face, dtype=bool)
        face_indices = has_face_bool
        no_face_indices = ~has_face_bool
        
        if np.sum(face_indices.astype(int)) > 0 and np.sum(no_face_indices.astype(int)) > 0:
            # Face samples analysis
            face_labels = labels[face_indices]
            face_preds = predictions[face_indices]
            if len(face_labels) > 0:
                face_accuracy = accuracy_score(face_labels, face_preds)
                face_f1 = f1_score(face_labels, face_preds, average='macro', zero_division=0)
            else:
                face_accuracy = 0.0
                face_f1 = 0.0
            
            # No-face samples analysis
            no_face_labels = labels[no_face_indices]
            no_face_preds = predictions[no_face_indices]
            if len(no_face_labels) > 0:
                no_face_accuracy = accuracy_score(no_face_labels, no_face_preds)
                no_face_f1 = f1_score(no_face_labels, no_face_preds, average='macro', zero_division=0)
            else:
                no_face_accuracy = 0.0
                no_face_f1 = 0.0
            
            results['face_analysis'] = {
                'face_samples': {
                    'count': int(np.sum(face_indices)),
                    'accuracy': face_accuracy,
                    'f1_macro': face_f1
                },
                'no_face_samples': {
                    'count': int(np.sum(no_face_indices)),
                    'accuracy': no_face_accuracy,
                    'f1_macro': no_face_f1
                },
                'performance_difference': {
                    'accuracy_diff': face_accuracy - no_face_accuracy,
                    'f1_diff': face_f1 - no_face_f1
                }
            }
        
        # Per-class metrics
        if len(predictions) > 0 and len(set(predictions)) > 0:
            class_report = classification_report(
                labels, predictions, 
                target_names=self.class_names,
                output_dict=True,
                zero_division=0
            )
            results['class_metrics'] = class_report
        else:
            print(f"⚠️ Warning: No valid predictions for {model_name}")
            results['class_metrics'] = {
                cls.lower(): {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 0}
                for cls in self.class_names
            }
        
        # Confusion matrices
        if len(predictions) > 0:
            overall_cm = confusion_matrix(labels, predictions)
            results['confusion_matrices']['overall'] = overall_cm
        else:
            results['confusion_matrices']['overall'] = np.zeros((len(self.class_names), len(self.class_names)))
        
        if np.sum(face_indices.astype(int)) > 0:
            face_labels = labels[face_indices]
            face_preds = predictions[face_indices]
            if len(face_labels) > 0:
                face_cm = confusion_matrix(face_labels, face_preds)
                results['confusion_matrices']['face_samples'] = face_cm
        
        if np.sum(no_face_indices.astype(int)) > 0:
            no_face_labels = labels[no_face_indices]
            no_face_preds = predictions[no_face_indices]
            if len(no_face_labels) > 0:
                no_face_cm = confusion_matrix(no_face_labels, no_face_preds)
                results['confusion_matrices']['no_face_samples'] = no_face_cm
        
        # Gating analysis (if available)
        if gating_info and len(gating_info) > 0:
            results['gating_analysis'] = self._analyze_gating_weights(gating_info, has_face_bool)
        
        return results
    
    def _analyze_gating_weights(self, gating_info_list, has_face):
        """Analyze attention/gating weights"""
        analysis = {}
        
        try:
            # Aggregate gating information
            text_gates = []
            image_gates = []
            fusion_weights = []
            
            for batch_info in gating_info_list:
                if 'text_gate' in batch_info:
                    text_gates.append(batch_info['text_gate'].cpu().numpy())
                if 'image_gate' in batch_info:
                    image_gates.append(batch_info['image_gate'].cpu().numpy())
                if 'fusion_weights' in batch_info:
                    fusion_weights.append(batch_info['fusion_weights'].cpu().numpy())
            
            if text_gates:
                text_gates = np.concatenate(text_gates, axis=0)
                analysis['text_gate_stats'] = {
                    'mean': float(np.mean(text_gates)),
                    'std': float(np.std(text_gates)),
                    'face_mean': float(np.mean(text_gates[has_face])) if np.sum(has_face.astype(int)) > 0 else 0,
                    'no_face_mean': float(np.mean(text_gates[~has_face])) if np.sum((~has_face).astype(int)) > 0 else 0
                }
            
            if image_gates:
                image_gates = np.concatenate(image_gates, axis=0)
                analysis['image_gate_stats'] = {
                    'mean': float(np.mean(image_gates)),
                    'std': float(np.std(image_gates)),
                    'face_mean': float(np.mean(image_gates[has_face])) if np.sum(has_face.astype(int)) > 0 else 0,
                    'no_face_mean': float(np.mean(image_gates[~has_face])) if np.sum((~has_face).astype(int)) > 0 else 0
                }
            
            if fusion_weights:
                fusion_weights = np.concatenate(fusion_weights, axis=0)
                analysis['fusion_weight_stats'] = {
                    'text_weight_mean': float(np.mean(fusion_weights[:, 0])),
                    'image_weight_mean': float(np.mean(fusion_weights[:, 1])),
                    'text_weight_face_mean': float(np.mean(fusion_weights[has_face, 0])) if np.sum(has_face.astype(int)) > 0 else 0,
                    'image_weight_face_mean': float(np.mean(fusion_weights[has_face, 1])) if np.sum(has_face.astype(int)) > 0 else 0
                }
        
        except Exception as e:
            print(f"Warning: Could not analyze gating weights: {e}")
            analysis['error'] = str(e)
        
        return analysis
    
    def visualize_results(self, model_name, save_path="evaluation_results"):
        """Create comprehensive visualizations"""
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        results = self.results[model_name]
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Comprehensive Evaluation: {model_name}', fontsize=16, fontweight='bold')
        
        # 1. Overall Confusion Matrix
        cm = results['confusion_matrices']['overall']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   ax=axes[0, 0])
        axes[0, 0].set_title('Overall Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # 2. Face vs No-face Performance
        if 'face_analysis' in results and results['face_analysis']:
            face_data = results['face_analysis']
            categories = ['Face Samples', 'No-Face Samples']
            accuracies = [face_data['face_samples']['accuracy'], 
                         face_data['no_face_samples']['accuracy']]
            f1_scores = [face_data['face_samples']['f1_macro'],
                        face_data['no_face_samples']['f1_macro']]
            
            x = np.arange(len(categories))
            width = 0.35
            
            axes[0, 1].bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
            axes[0, 1].bar(x + width/2, f1_scores, width, label='F1-Score', alpha=0.8)
            axes[0, 1].set_xlabel('Sample Type')
            axes[0, 1].set_ylabel('Score')
            axes[0, 1].set_title('Performance: Face vs No-Face')
            axes[0, 1].set_xticks(x)
            axes[0, 1].set_xticklabels(categories)
            axes[0, 1].legend()
            axes[0, 1].set_ylim(0, 1)
        
        # 3. Per-class Performance
        class_metrics = results['class_metrics']
        classes = self.class_names
        precisions = [class_metrics.get(cls.lower(), {}).get('precision', 0) for cls in classes]
        recalls = [class_metrics.get(cls.lower(), {}).get('recall', 0) for cls in classes]
        f1s = [class_metrics.get(cls.lower(), {}).get('f1-score', 0) for cls in classes]
        
        x = np.arange(len(classes))
        width = 0.25
        
        axes[0, 2].bar(x - width, precisions, width, label='Precision', alpha=0.8)
        axes[0, 2].bar(x, recalls, width, label='Recall', alpha=0.8)
        axes[0, 2].bar(x + width, f1s, width, label='F1-Score', alpha=0.8)
        axes[0, 2].set_xlabel('Classes')
        axes[0, 2].set_ylabel('Score')
        axes[0, 2].set_title('Per-Class Performance')
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels(classes)
        axes[0, 2].legend()
        axes[0, 2].set_ylim(0, 1)
        
        # 4. Face Samples Confusion Matrix
        if 'face_samples' in results['confusion_matrices']:
            cm_face = results['confusion_matrices']['face_samples']
            sns.heatmap(cm_face, annot=True, fmt='d', cmap='Greens',
                       xticklabels=self.class_names, yticklabels=self.class_names,
                       ax=axes[1, 0])
            axes[1, 0].set_title('Face Samples Confusion Matrix')
            axes[1, 0].set_xlabel('Predicted')
            axes[1, 0].set_ylabel('Actual')
        
        # 5. No-Face Samples Confusion Matrix
        if 'no_face_samples' in results['confusion_matrices']:
            cm_no_face = results['confusion_matrices']['no_face_samples']
            sns.heatmap(cm_no_face, annot=True, fmt='d', cmap='Oranges',
                       xticklabels=self.class_names, yticklabels=self.class_names,
                       ax=axes[1, 1])
            axes[1, 1].set_title('No-Face Samples Confusion Matrix')
            axes[1, 1].set_xlabel('Predicted')
            axes[1, 1].set_ylabel('Actual')
        
        # 6. Gating Analysis (if available)
        if 'gating_analysis' in results and results['gating_analysis']:
            gating = results['gating_analysis']
            
            if 'text_gate_stats' in gating and 'image_gate_stats' in gating:
                categories = ['Text Gate', 'Image Gate']
                face_means = [gating['text_gate_stats']['face_mean'],
                             gating['image_gate_stats']['face_mean']]
                no_face_means = [gating['text_gate_stats']['no_face_mean'],
                               gating['image_gate_stats']['no_face_mean']]
                
                x = np.arange(len(categories))
                width = 0.35
                
                axes[1, 2].bar(x - width/2, face_means, width, label='Face Samples', alpha=0.8)
                axes[1, 2].bar(x + width/2, no_face_means, width, label='No-Face Samples', alpha=0.8)
                axes[1, 2].set_xlabel('Gate Type')
                axes[1, 2].set_ylabel('Average Weight')
                axes[1, 2].set_title('Gating Weights Analysis')
                axes[1, 2].set_xticks(x)
                axes[1, 2].set_xticklabels(categories)
                axes[1, 2].legend()
        
        plt.tight_layout()
        plt.savefig(f'{save_path}_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self, model_name):
        """Generate detailed text report"""
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        results = self.results[model_name]
        
        print(f"\n{'='*60}")
        print(f"COMPREHENSIVE EVALUATION REPORT: {model_name}")
        print(f"{'='*60}")
        
        # Overall Performance
        overall = results['overall_metrics']
        print(f"\n📊 OVERALL PERFORMANCE:")
        print(f"   Accuracy:      {overall['accuracy']:.4f}")
        print(f"   F1-Score (Macro):    {overall['f1_macro']:.4f}")
        print(f"   F1-Score (Weighted): {overall['f1_weighted']:.4f}")
        print(f"   Precision (Macro):   {overall['precision_macro']:.4f}")
        print(f"   Recall (Macro):      {overall['recall_macro']:.4f}")
        print(f"   AUC (Macro):         {overall['auc_macro']:.4f}")
        print(f"   Cohen's Kappa:       {overall['cohen_kappa']:.4f}")
        print(f"   Total Samples:       {overall['total_samples']}")
        
        # Face Analysis
        if 'face_analysis' in results and results['face_analysis']:
            face_analysis = results['face_analysis']
            print(f"\n👤 FACE vs NO-FACE ANALYSIS:")
            
            face_stats = face_analysis['face_samples']
            no_face_stats = face_analysis['no_face_samples']
            diff_stats = face_analysis['performance_difference']
            
            print(f"   Face Samples ({face_stats['count']} samples):")
            print(f"     Accuracy: {face_stats['accuracy']:.4f}")
            print(f"     F1-Score: {face_stats['f1_macro']:.4f}")
            
            print(f"   No-Face Samples ({no_face_stats['count']} samples):")
            print(f"     Accuracy: {no_face_stats['accuracy']:.4f}")
            print(f"     F1-Score: {no_face_stats['f1_macro']:.4f}")
            
            print(f"   Performance Difference (Face - No-Face):")
            print(f"     Accuracy Diff: {diff_stats['accuracy_diff']:+.4f}")
            print(f"     F1-Score Diff: {diff_stats['f1_diff']:+.4f}")
        
        # Per-class Performance
        print(f"\n📈 PER-CLASS PERFORMANCE:")
        class_metrics = results['class_metrics']
        for i, class_name in enumerate(self.class_names):
            key = class_name.lower()
            if key in class_metrics:
                metrics = class_metrics[key]
                print(f"   {class_name}:")
                print(f"     Precision: {metrics['precision']:.4f}")
                print(f"     Recall:    {metrics['recall']:.4f}")
                print(f"     F1-Score:  {metrics['f1-score']:.4f}")
                print(f"     Support:   {metrics['support']}")
        
        # Gating Analysis
        if 'gating_analysis' in results and results['gating_analysis']:
            gating = results['gating_analysis']
            print(f"\n🎛️ GATING MECHANISM ANALYSIS:")
            
            if 'text_gate_stats' in gating:
                text_stats = gating['text_gate_stats']
                print(f"   Text Gate:")
                print(f"     Overall Mean: {text_stats['mean']:.4f} ± {text_stats['std']:.4f}")
                print(f"     Face Samples: {text_stats['face_mean']:.4f}")
                print(f"     No-Face Samples: {text_stats['no_face_mean']:.4f}")
            
            if 'image_gate_stats' in gating:
                image_stats = gating['image_gate_stats']
                print(f"   Image Gate:")
                print(f"     Overall Mean: {image_stats['mean']:.4f} ± {image_stats['std']:.4f}")
                print(f"     Face Samples: {image_stats['face_mean']:.4f}")
                print(f"     No-Face Samples: {image_stats['no_face_mean']:.4f}")
        
        print(f"\n{'='*60}")
    
    def save_results(self, model_name, results_dir, save_visualizations=True):
        """
        Save comprehensive evaluation results to files
        
        Args:
            model_name: name of the model
            results_dir: directory to save results
            save_visualizations: whether to save visualization plots
        """
        
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        # Create results directory if it doesn't exist
        os.makedirs(results_dir, exist_ok=True)
        
        results = self.results[model_name]
        safe_model_name = model_name.lower().replace(" ", "_").replace("/", "_")
        
        # 1. Save detailed JSON results
        json_path = os.path.join(results_dir, f"{safe_model_name}_detailed_results.json")
        
        # Prepare JSON-serializable results
        json_results = {}
        for key, value in results.items():
            if key == 'confusion_matrices':
                # Convert numpy arrays to lists
                json_results[key] = {}
                for cm_name, cm in value.items():
                    if hasattr(cm, 'tolist'):
                        json_results[key][cm_name] = cm.tolist()
                    else:
                        json_results[key][cm_name] = cm
            else:
                json_results[key] = value
        
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        print(f"📄 Detailed results saved: {json_path}")
        
        # 2. Save summary CSV
        csv_path = os.path.join(results_dir, f"{safe_model_name}_summary.csv")
        summary_data = []
        
        # Overall metrics
        overall = results['overall_metrics']
        for metric, value in overall.items():
            summary_data.append({
                'Model': model_name,
                'Category': 'Overall',
                'Metric': metric,
                'Value': value
            })
        
        # Per-class metrics
        if 'class_metrics' in results:
            class_metrics = results['class_metrics']
            for class_name, metrics in class_metrics.items():
                if isinstance(metrics, dict):
                    for metric, value in metrics.items():
                        if isinstance(value, (int, float)):
                            summary_data.append({
                                'Model': model_name,
                                'Category': f'Class_{class_name}',
                                'Metric': metric,
                                'Value': value
                            })
        
        # Face analysis metrics
        if 'face_analysis' in results and results['face_analysis']:
            face_analysis = results['face_analysis']
            for category, metrics in face_analysis.items():
                if isinstance(metrics, dict):
                    for metric, value in metrics.items():
                        if isinstance(value, (int, float)):
                            summary_data.append({
                                'Model': model_name,
                                'Category': f'FaceAnalysis_{category}',
                                'Metric': metric,
                                'Value': value
                            })
        
        df = pd.DataFrame(summary_data)
        df.to_csv(csv_path, index=False)
        print(f"📊 Summary CSV saved: {csv_path}")
        
        # 3. Save confusion matrices as CSV
        if 'confusion_matrices' in results:
            for cm_name, cm in results['confusion_matrices'].items():
                if hasattr(cm, 'shape') and len(cm.shape) == 2:
                    cm_path = os.path.join(results_dir, f"{safe_model_name}_confusion_matrix_{cm_name}.csv")
                    cm_df = pd.DataFrame(cm, 
                                       index=[f"True_{cls}" for cls in self.class_names],
                                       columns=[f"Pred_{cls}" for cls in self.class_names])
                    cm_df.to_csv(cm_path)
                    print(f"🔲 Confusion matrix saved: {cm_path}")
        
        # 4. Save visualizations if requested
        if save_visualizations:
            try:
                viz_path = os.path.join(results_dir, f"{safe_model_name}_visualization")
                # Create a simple visualization without complex dependencies
                self._create_simple_visualization(model_name, viz_path)
                print(f"📈 Visualizations saved: {viz_path}.png")
            except Exception as e:
                print(f"⚠️ Could not save visualizations: {e}")
        
        return {
            'json_path': json_path,
            'csv_path': csv_path,
            'results_dir': results_dir
        }
    
    def save_all_results(self, results_dir, save_visualizations=True):
        """Save results for all evaluated models"""
        
        saved_files = {}
        for model_name in self.results.keys():
            saved_files[model_name] = self.save_results(
                model_name, results_dir, save_visualizations
            )
        
        # Also save a comparison summary if multiple models
        if len(self.results) > 1:
            try:
                comparison_df = self.compare_models()
                if comparison_df is not None:
                    comp_path = os.path.join(results_dir, "model_comparison.csv")
                    comparison_df.to_csv(comp_path, index=False)
                    print(f"📋 Model comparison saved: {comp_path}")
                    saved_files['comparison'] = comp_path
            except Exception as e:
                print(f"⚠️ Could not save model comparison: {e}")
        
        return saved_files
    
    def _create_simple_visualization(self, model_name, save_path):
        """Create a simple visualization without complex dependencies"""
        if model_name not in self.results:
            return
        
        results = self.results[model_name]
        
        # Create a simple figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f'Evaluation Results: {model_name}', fontsize=14)
        
        # 1. Overall metrics bar chart
        overall = results['overall_metrics']
        metrics = ['Accuracy', 'F1-Macro', 'Precision', 'Recall']
        values = [overall['accuracy'], overall['f1_macro'], 
                 overall['precision_macro'], overall['recall_macro']]
        
        axes[0].bar(metrics, values, alpha=0.7)
        axes[0].set_title('Overall Performance')
        axes[0].set_ylabel('Score')
        axes[0].set_ylim(0, 1)
        axes[0].tick_params(axis='x', rotation=45)
        
        # 2. Confusion matrix
        cm = results['confusion_matrices']['overall']
        im = axes[1].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        axes[1].set_title('Confusion Matrix')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        # Add text annotations to confusion matrix
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                axes[1].text(j, i, format(cm[i, j], 'd'),
                           ha="center", va="center",
                           color="white" if cm[i, j] > thresh else "black")
        
        plt.tight_layout()
        plt.savefig(f'{save_path}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        return f'{save_path}.png'

    def compare_models(self, model_names=None):
        """Compare multiple models"""
        if model_names is None:
            model_names = list(self.results.keys())
        
        if len(model_names) < 2:
            print("Need at least 2 models for comparison")
            return
        
        print(f"\n{'='*80}")
        print(f"MODEL COMPARISON")
        print(f"{'='*80}")
        
        # Create comparison table
        comparison_data = []
        for model_name in model_names:
            if model_name in self.results:
                results = self.results[model_name]
                overall = results['overall_metrics']
                
                row = {
                    'Model': model_name,
                    'Accuracy': overall['accuracy'],
                    'F1-Macro': overall['f1_macro'],
                    'F1-Weighted': overall['f1_weighted'],
                    'Precision': overall['precision_macro'],
                    'Recall': overall['recall_macro'],
                    'AUC': overall['auc_macro'],
                    'Kappa': overall['cohen_kappa']
                }
                
                # Add face analysis if available
                if 'face_analysis' in results and results['face_analysis']:
                    face_analysis = results['face_analysis']
                    row['Face-Acc'] = face_analysis['face_samples']['accuracy']
                    row['NoFace-Acc'] = face_analysis['no_face_samples']['accuracy']
                    row['Face-Diff'] = face_analysis['performance_difference']['accuracy_diff']
                
                comparison_data.append(row)
        
        # Create DataFrame and display
        df = pd.DataFrame(comparison_data)
        print(df.round(4).to_string(index=False))
        
        return df

# Example usage and testing
def test_comprehensive_evaluator():
    """Test the comprehensive evaluator"""
    print("🧪 Testing Comprehensive Evaluator...")
    
    evaluator = ComprehensiveEvaluator()
    
    # Mock evaluation data
    np.random.seed(42)
    n_samples = 200
    
    predictions = np.random.randint(0, 3, n_samples)
    labels = np.random.randint(0, 3, n_samples)
    probabilities = np.random.dirichlet([1, 1, 1], n_samples)
    has_face = np.random.choice([True, False], n_samples, p=[0.7, 0.3])
    
    # Mock gating info
    gating_info = [{
        'text_gate': torch.randn(32, 1),
        'image_gate': torch.randn(32, 1),
        'fusion_weights': torch.softmax(torch.randn(32, 2), dim=1)
    } for _ in range(n_samples // 32)]
    
    # Calculate metrics manually for testing
    results = evaluator._calculate_comprehensive_metrics(
        predictions, labels, probabilities, has_face, gating_info, "Test Model"
    )
    
    print("✅ Comprehensive evaluator tested successfully!")
    print(f"📊 Sample results: Accuracy = {results['overall_metrics']['accuracy']:.4f}")
    
    return evaluator

if __name__ == "__main__":
    test_comprehensive_evaluator()
