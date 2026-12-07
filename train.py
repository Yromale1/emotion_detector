import os
import torch
from tqdm import tqdm
import time

# ============================================
# Training Loop with Tqdm Progress
# ============================================

def train_epoch(model, train_loader, criterion, optimizer, device='cpu'):
    """
    Train for one epoch with progress tracking.
    
    Args:
        model: PyTorch model
        train_loader: DataLoader with training data
        criterion: Loss function (e.g., CrossEntropyLoss)
        optimizer: Optimizer (e.g., Adam, SGD)
        device: 'cpu' or 'cuda'
    
    Returns:
        loss_values: List of losses per batch
        acc_values: List of accuracies per batch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Create tqdm progress bar
    progress_bar = tqdm(train_loader, desc='Training', unit='batch')
    
    for images, labels in progress_bar:
        # Move to device
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        
        # Compute loss and accuracy
        loss = criterion(outputs, labels)
        predicted = torch.argmax(outputs, dim=1)
        acc = (predicted == labels).float().mean()
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Update progress bar stats
        running_loss += loss.item()
        total += labels.size(0)
        correct += int(acc.item() * labels.size(0))
        
        # Update tqdm description
        current_acc = 100. * correct / total
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{current_acc:.2f}%'})
    
    return running_loss / len(train_loader), current_acc

def validate(model, val_loader, criterion, device='cpu'):
    """
    Evaluate model without training on validation set.
    
    Args:
        model: PyTorch model (set to eval mode)
        val_loader: DataLoader with validation data
        criterion: Loss function
        device: 'cpu' or 'cuda'
    
    Returns:
        loss_value: Average loss
        acc_value: Accuracy
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(val_loader, desc='Validation', unit='batch')
    
    with torch.no_grad():
        for images, labels in progress_bar:
            # Move to device
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Compute accuracy
            predicted = torch.argmax(outputs, dim=1)
            acc = (predicted == labels).float().mean()
            
            running_loss += loss.item()
            total += labels.size(0)
            correct += int(acc.item() * labels.size(0))
    
    return running_loss / len(val_loader), 100. * correct / total


# ============================================
# Main Training Function
# ============================================

def train_model(model, train_loader, val_loader, criterion, optimizer, device='cpu', epochs=10):
    """
    Train model for multiple epochs with progress tracking.
    
    Args:
        model: PyTorch model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler (optional)
        device: 'cpu' or 'cuda'
        epochs: Number of training epochs
    
    Returns:
        history: Dictionary with training/validation metrics
    """
    # Initialize history tracking
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print(f"\n{'='*60}")
    print("Starting Training")
    print(f"{'='*60}\n")

    os.makedirs('models', exist_ok=True)
    
    start_time = time.time()

    best_loss = float("inf")
    
    for epoch in range(epochs):
        # Train one epoch
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Record metrics
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch summary with tqdm
        print(f"Epoch {epoch + 1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} (Acc: {train_acc:.2f}%) | "
              f"Val Loss: {val_loss:.4f} (Acc: {val_acc:.2f}%)")
        
        # Save best model if validation accuracy improved
        if val_loss < best_loss:
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'epoch': epoch + 1,
                'val_acc': val_acc
            }
            torch.save(
                checkpoint,
                "models/best.pt"
            )
    
    print(f"\n{'='*60}")
    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed/60:.2f} minutes")
    print(f"{'='*60}\n")
    
    return history
