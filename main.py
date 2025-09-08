import sys
import torch
from data_loader import get_data_loaders
from model import get_model
from trainer import train_model, plot_history

def main():
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    config = {
        'batch_size': 128,
        'num_epochs': 15,
        'learning_rate': 0.001,
        'model_save_dir':'models'
    }

    print("="*50)
    print("Fashion-MNIST Classification Project")
    print("="*50)
    print(f"config: {config}")
    print("="*50)

    print("\n[step1/4] Loading data...")
    train_loader, test_loader = get_data_loaders(config['batch_size'])

    print("\n[step1/4] Building model...")
    model = get_model()
    print(f"Model architecture: \n{model}")

    print("\n[step1/4] Training model...")
    history = train_model(model, train_loader, test_loader, num_epochs=config['num_epochs'], lr=config['learning_rate'],
                          save_dir=config['model_save_dir'])

    print("\n[step1/4] Saving training history...")
    plot_history(history)

    print("\nAll down! Results saved in current directory.")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        sys.exit(1)