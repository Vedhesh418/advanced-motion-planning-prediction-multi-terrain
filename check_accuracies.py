#!/usr/bin/env python3
"""
Script to analyze and display current training and testing accuracies for ADVANCE model
"""

import json
import numpy as np

def analyze_accuracies():
    """Analyze and display current accuracies"""
    
    # Load results
    with open('results/advanced_transformer_results.json', 'r') as f:
        results = json.load(f)
    
    train_losses = results['training']['train_losses']
    val_losses = results['training']['val_losses']
    evaluation = results['evaluation']
    
    print("🎯 ADVANCE Model - Current Training and Testing Accuracies")
    print("=" * 60)
    
    # Training Accuracies
    print("\n📊 TRAINING ACCURACIES:")
    print(f"  Final Training Loss: {train_losses[-1]:.4f}")
    print(f"  Best Training Loss: {min(train_losses):.4f}")
    print(f"  Average Training Loss: {np.mean(train_losses):.4f}")
    training_improvement = ((train_losses[0] - train_losses[-1]) / train_losses[0] * 100)
    print(f"  Training Loss Reduction: {training_improvement:.1f}%")
    
    # Validation Accuracies
    print("\n📊 VALIDATION ACCURACIES:")
    print(f"  Final Validation Loss: {val_losses[-1]:.4f}")
    print(f"  Best Validation Loss: {min(val_losses):.4f}")
    print(f"  Average Validation Loss: {np.mean(val_losses):.4f}")
    validation_improvement = ((val_losses[0] - val_losses[-1]) / val_losses[0] * 100)
    print(f"  Validation Loss Reduction: {validation_improvement:.1f}%")
    
    # Testing Accuracies
    print("\n📊 TESTING ACCURACIES:")
    print(f"  Test MSE: {evaluation['mse']:.4f}")
    print(f"  Test MAE: {evaluation['mae']:.4f}")
    print(f"  Test RMSE: {evaluation['rmse']:.4f}")
    print(f"  Test 95th Percentile Error: {evaluation['percentile_95']:.4f}")
    print(f"  Average Inference Time: {evaluation['avg_inference_time']:.2f}ms")
    
    # Performance Analysis
    print("\n🎯 PERFORMANCE ANALYSIS:")
    
    # Accuracy Assessment
    if evaluation['rmse'] < 0.1:
        accuracy_level = "EXCELLENT"
    elif evaluation['rmse'] < 0.2:
        accuracy_level = "GOOD"
    elif evaluation['rmse'] < 0.5:
        accuracy_level = "ACCEPTABLE"
    else:
        accuracy_level = "NEEDS IMPROVEMENT"
    
    print(f"  Accuracy Level: {accuracy_level} (RMSE: {evaluation['rmse']:.4f})")
    
    # Inference Speed Assessment
    if evaluation['avg_inference_time'] < 10:
        speed_level = "FAST"
    elif evaluation['avg_inference_time'] < 50:
        speed_level = "MODERATE"
    else:
        speed_level = "SLOW"
    
    print(f"  Inference Speed: {speed_level} ({evaluation['avg_inference_time']:.2f}ms)")
    
    # Training Efficiency
    print(f"  Training Efficiency: {training_improvement:.1f}% loss reduction")
    print(f"  Validation Efficiency: {validation_improvement:.1f}% loss reduction")
    
    # Overall Assessment
    print("\n🏆 OVERALL ASSESSMENT:")
    if accuracy_level == "EXCELLENT" and speed_level == "FAST":
        print("  ✅ EXCELLENT: Model is production-ready!")
    elif accuracy_level in ["EXCELLENT", "GOOD"] and speed_level in ["FAST", "MODERATE"]:
        print("  ✅ GOOD: Model is ready for deployment!")
    elif accuracy_level == "ACCEPTABLE":
        print("  ⚠️ ACCEPTABLE: Model needs some improvements")
    else:
        print("  ❌ NEEDS WORK: Model requires significant improvements")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    analyze_accuracies()

