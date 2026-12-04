"""
Train a Keras neural network for the semibatch reactor temperature dynamics.
This script generates training data from the physical model and trains a neural network
to predict dTr/dt, then saves it as semibatch_neural_ode.h5 for use in semibatch_cs1_style.py
"""
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from pyomo.environ import SolverFactory, value
from tensorflow import keras
import matplotlib.pyplot as plt
from pydoe import lhs
from IPython import embed



def generate_training_data_DOE():
    """
    Generate training data by evaluating the physical semibatch model.

    Returns:
        X: Input features (n_samples, 7)
           [Ca, Cb, Vr, Tr, Tj, Tc, Fa]
        y: Target values (n_samples,) - dTr/dt
    """
    print("Generating training data from physical model...")

    # 1. Define number of inputs and samples
    n_inputs = 7
    n_samples = 10000

    # 2. Define lower and upper bounds
    lower_bounds = np.array([
        0.0,    # Ca
        0.0,    # Cb
        0.1,    # Vr (avoid division by zero)
        288.0,  # Tr
        288.0,  # Tj
        288.0,  # Tc
        0.0     # Fa
    ])

    upper_bounds = np.array([
        15.0,   # Ca
        15.0,   # Cb
        2.0,    # Vr
        453.0,  # Tr
        453.0,  # Tj
        432.0,  # Tc
        0.05    # Fa
    ])

    # 3. Generate Latin Hypercube samples
    X_unit = lhs(
        n_inputs,
        samples=n_samples,
        criterion='maximin',
        random_state=42
    )

    # 4. Scale samples to physical bounds
    X = lower_bounds + X_unit * (upper_bounds - lower_bounds)

    Ca, Cb, Vr, Tr, Tj, Tc, Fa = X.T

    # 5. Physical model parameters
    k1 = 15.01
    k2 = 85.01
    E1 = 30000.0
    E2 = 40000.0
    R = 8.314

    Mwa = 50.0
    rhor = 1000.0
    cpr = 3.9
    Tf = 300.0

    deltaH1 = -40000.0
    deltaH2 = -50000.0

    alphaj = 0.8
    alphac = 0.7
    Aj = 5.0
    Ac = 3.0
    Vr0 = 1.0

    # 6. Calculate reaction rates
    r1 = k1 * np.exp(-E1 / (R * Tr)) * Ca
    r2 = k2 * np.exp(-E2 / (R * Tr)) * Cb

    # 7. Calculate individual energy balance terms
    feed_heat = (
        Fa * Mwa * cpr / Vr * (Tf - Tr)
    )

    reaction_heat = (
        -r1 * deltaH1
        -r2 * deltaH2
    )

    jacket_heat = (
        alphaj * Aj / Vr0 * (Tj - Tr)
    )

    cooling_heat = (
        alphac * Ac / Vr0 * (Tc - Tr)
    )

    # 8. Calculate dTr/dt
    y = (
        feed_heat
        + reaction_heat
        + jacket_heat
        + cooling_heat
    ) / (rhor * cpr)

    print("Shape of X:", X.shape)
    print("Shape of y:", y.shape)
    print("First 5 samples:\n", np.round(X[:5], 3))
    print("First 5 targets:\n", np.round(y[:5], 6))

    return X, y



def analyze_data(X, y):
    """Analyze and visualize the training data."""
    print("\n=== Data Analysis ===")
    print(f"Number of samples: {len(X)}")

    feature_names = ['Ca', 'Cb', 'Vr', 'Tj', 'Tc', 'Fa']
    print("\nInput feature statistics:")
    for i, name in enumerate(feature_names):
        print(
            f"  {name}: mean={X[:, i].mean():.4f}, std={X[:, i].std():.4f}, "
            f"min={X[:, i].min():.4f}, max={X[:, i].max():.4f}"
        )

    print(f"\nTarget (dTr/dt) statistics:")
    print(
        f"  mean={y.mean():.6f}, std={y.std():.6f}, "
        f"min={y.min():.6f}, max={y.max():.6f}"
    )

    plt.figure(figsize=(12, 8))

    for i, name in enumerate(feature_names):
        plt.subplot(2, 3, i + 1)
        plt.hist(X[:, i], bins=30, alpha=0.7)
        plt.title(name)
        plt.xlabel('Value')
        plt.ylabel('Frequency')

    plt.subplot(2, 3, 6)
    plt.hist(y, bins=30, alpha=0.7, color='red')
    plt.title('dTr/dt')
    plt.xlabel('Value')
    plt.ylabel('Frequency')

    plt.tight_layout()
    plt.savefig('semibatch_data_analysis.png', dpi=150, bbox_inches='tight')
    print("  Saved data analysis to semibatch_data_analysis.png")



def train_neural_network(X, y):
    """
    Train a neural network to predict dTr/dt.

    Args:
        X: Input features (n_samples, 7)
           [Ca, Cb, Vr, Tr, Tj, Tc, Fa]
        y: Target values (n_samples,) - dTr/dt

    Returns:
        Trained Keras model
    """
    print("\n=== Training Neural Network ===")

    # Reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    # Ensure correct dimensions
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    assert X.shape[1] == 7, "Expected 7 input features"

    # Train/validation split
    val_size = int(0.2 * len(X))
    indices = np.random.permutation(len(X))

    train_idx = indices[val_size:]
    val_idx = indices[:val_size]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")

    # Normalize inputs using training data only
    normalizer = keras.layers.Normalization(axis=-1)
    normalizer.adapt(X_train)

    # Normalize target
    y_mean = np.mean(y_train)
    y_std = np.std(y_train)

    y_train_norm = (y_train - y_mean) / y_std
    y_val_norm = (y_val - y_mean) / y_std

    # Build neural network
    model = keras.Sequential([
        keras.layers.Input(shape=(7,)),
        normalizer,

        keras.layers.Dense(20, activation='tanh'),
        keras.layers.Dense(1)
    ])

    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    model.compile(
        optimizer=optimizer,
        loss='mean_squared_error'
    )

    # Training callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=100,
            restore_best_weights=True
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=20,
            min_lr=1e-6
        )
    ]

    print("Training...")

    history = model.fit(
        X_train,
        y_train_norm,
        validation_data=(X_val, y_val_norm),
        epochs=5000,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate predictions in original target units
    y_train_pred = model.predict(X_train, verbose=0).flatten()
    y_val_pred = model.predict(X_val, verbose=0).flatten()

    y_train_pred = y_train_pred * y_std + y_mean
    y_val_pred = y_val_pred * y_std + y_mean

    train_loss = np.mean((y_train.flatten() - y_train_pred)**2)
    val_loss = np.mean((y_val.flatten() - y_val_pred)**2)

    print("\nFinal Performance:")
    print(f"  Training Loss (MSE): {train_loss:.8f}")
    print(f"  Validation Loss (MSE): {val_loss:.8f}")
    print(f"  Training R²: {compute_r2(y_train, y_train_pred):.4f}")
    print(f"  Validation R²: {compute_r2(y_val, y_val_pred):.4f}")

    # Store target scaling parameters for later prediction
    model.y_mean = float(y_mean)
    model.y_std = float(y_std)

    plot_training_history(history)

    return model, (y_mean, y_std)



def compute_r2(y_true, y_pred):
    """Compute R² score."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)

    if ss_tot == 0:
        return np.nan

    return 1 - (ss_res / ss_tot)


def plot_training_history(history):
    """Plot training history."""
    plt.figure(figsize=(10, 5))

    plt.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss')

    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('semibatch_training_history.png', dpi=150, bbox_inches='tight')
    print("  Saved training history to semibatch_training_history.png")



def plot_predictions(model, X, y_true, y_scaling, num_samples=1000):
    """Plot predictions vs actual values."""

    y_mean, y_std = y_scaling

    X = np.asarray(X)
    y_true = np.asarray(y_true).flatten()

    if len(X) > num_samples:
        indices = np.random.choice(
            len(X), num_samples, replace=False
        )
        X = X[indices]
        y_true = y_true[indices]

    # Predict and reverse target normalization
    y_pred = model.predict(X, verbose=0).flatten()
    y_pred = y_pred * y_std + y_mean

    plt.figure(figsize=(10, 6))

    plt.scatter(y_true, y_pred, alpha=0.5, s=20)

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        'r--',
        linewidth=2,
        label='Perfect prediction'
    )

    plt.xlabel('Actual dTr/dt')
    plt.ylabel('Predicted dTr/dt')

    plt.title(
        f'Predictions vs Actual (R² = '
        f'{compute_r2(y_true, y_pred):.4f})'
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        'semibatch_predictions.png',
        dpi=150,
        bbox_inches='tight'
    )

    print("  Saved predictions to semibatch_predictions.png")




def main():
    """Main training function."""

    print("=" * 70)
    print("Semibatch Reactor Neural Network Training")
    print("=" * 70)

    print("\n1. Generating training data...")

    X, y = generate_training_data_DOE()

    print("\nInput dimensions:", X.shape)
    print("Target dimensions:", y.shape)

    analyze_data(X, y)

    print("\n2. Training neural network...")

    model, y_scaling = train_neural_network(X, y)

    print("\n3. Analyzing predictions...")

    plot_predictions(model, X, y, y_scaling)

    model_filename = "semibatch_neural_ode.keras"

    print(f"\n4. Saving model to {model_filename}...")

    model.save(model_filename)

    # Save target scaling parameters separately
    np.savez(
        "semibatch_scaling.npz",
        y_mean=y_scaling[0],
        y_std=y_scaling[1]
    )

    print("Model and scaling parameters saved successfully")

    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)

    print("\nThe trained model is ready for use.")
    print("Input order: [Ca, Cb, Vr, Tr, Tj, Tc, Fa]")

    return model


if __name__ == "__main__":
    try:
        import tensorflow as tf

        print(f"TensorFlow version: {tf.__version__}")

        main()

    except ImportError:
        print("Error: TensorFlow/Keras not found.")
        print("Install with: pip install tensorflow")
        sys.exit(1)
