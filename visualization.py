import torch
import numpy as np
import matplotlib.pyplot as plt

def loss_plot(train_losses, test_losses):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-', linewidth=2, label='Train Loss')
    plt.plot(test_losses, 'r-', linewidth=2, label='Test Loss')
    plt.title('Training and Test Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, 'b-', linewidth=2, label='Train Loss')
    plt.plot(test_losses, 'r-', linewidth=2, label='Test Loss')
    plt.title('Training and Test Loss (Log Scale)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log)')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('train_test_loss.png', dpi=300, bbox_inches='tight')
    plt.show()
    
def visualization(prediction, displacement, coords_2d, disp_normalizer):
    rel_error = torch.norm(prediction[0, :, :, 0] - displacement[0, :, :, 0]) / torch.norm(displacement[0, :, :, 0])
    print(f"Relative error: {rel_error:.6f}")

    print("\nGenerating 2D grid visualization...")
    coords_np = coords_2d[0].cpu().numpy()
    true_displacement_np = displacement[0, :, :, 0].cpu().numpy()
    pred_displacement_np = prediction[0, :, :, 0].cpu().numpy()
        
    # Denormalize the data for visualization
    true_displacement_denorm = disp_normalizer.decode(torch.from_numpy(true_displacement_np).unsqueeze(-1)).squeeze(-1).numpy()
    pred_displacement_denorm = disp_normalizer.decode(torch.from_numpy(pred_displacement_np).unsqueeze(-1)).squeeze(-1).numpy()

    # Flatten the grid data back to point cloud for scatter plotting
    coords_flat = coords_2d.reshape(-1, 2)
    true_disp_flat = true_displacement_np.reshape(-1)
    pred_disp_flat = pred_displacement_np.reshape(-1)
    error_flat = np.abs(pred_disp_flat - true_disp_flat)
        
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
    # True displacement
    scatter1 = axes[0].scatter(coords_flat[:, 0], coords_flat[:, 1], c=true_disp_flat, cmap='viridis', s=10, alpha=0.8)
    axes[0].set_title('True Displacement Magnitude')
    axes[0].set_xlabel('X Coordinate')
    axes[0].set_ylabel('Y Coordinate')
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=axes[0], shrink=0.6, label='Displacement')
        
    # Predicted displacement
    scatter2 = axes[1].scatter(coords_flat[:, 0], coords_flat[:, 1], c=pred_disp_flat, cmap='viridis', s=10, alpha=0.8)
    axes[1].set_title('Predicted Displacement Magnitude')
    axes[1].set_xlabel('X Coordinate')
    axes[1].set_ylabel('Y Coordinate')
    axes[1].grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=axes[1], shrink=0.6, label='Displacement')
        
    # Error scatter
    scatter3 = axes[2].scatter(coords_flat[:, 0], coords_flat[:, 1], c=error_flat, cmap='Reds', s=10, alpha=0.8)
    axes[2].set_title('Absolute Error')
    axes[2].set_xlabel('X Coordinate')
    axes[2].set_ylabel('Y Coordinate')
    axes[2].grid(True, alpha=0.3)
    plt.colorbar(scatter3, ax=axes[2], shrink=0.6, label='Error')
        
    plt.tight_layout()
    plt.savefig('displacement_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()