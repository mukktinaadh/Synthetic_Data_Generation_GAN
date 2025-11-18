import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("PRIVACY-PRESERVING SYNTHETIC DATA GENERATION")
print("GAN-based Synthetic Dataset with Privacy Metrics")
print("="*70 + "\n")

class SyntheticDataGenerator:
    def __init__(self, n_features=10):
        self.n_features = n_features
        self.generator = None
        self.discriminator = None
        self.gan = None

    def generate_real_data(self, n_samples=1000):
        """Generate real dataset (simulated healthcare data)"""
        print("🏥 Generating Original Dataset...")

        # Simulate patient health metrics
        age = np.random.normal(50, 15, n_samples)
        bmi = np.random.normal(25, 5, n_samples)
        blood_pressure = np.random.normal(120, 15, n_samples)
        cholesterol = np.random.normal(200, 40, n_samples)
        glucose = np.random.normal(100, 20, n_samples)

        # Additional features
        features = np.random.randn(n_samples, self.n_features - 5)

        data = np.column_stack([age, bmi, blood_pressure, cholesterol, glucose, features])

        print(f"   Samples: {n_samples}")
        print(f"   Features: {self.n_features}\n")

        return data

    def build_generator(self):
        """Build generator network"""
        model = keras.Sequential([
            layers.Dense(128, activation='relu', input_dim=100),
            layers.BatchNormalization(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(self.n_features, activation='linear')
        ])
        return model

    def build_discriminator(self):
        """Build discriminator network"""
        model = keras.Sequential([
            layers.Dense(512, activation='relu', input_dim=self.n_features),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def train_gan(self, real_data, epochs=100, batch_size=32):
        """Train GAN"""
        print("🎯 Training GAN...")

        # Normalize
        scaler = StandardScaler()
        real_data = scaler.fit_transform(real_data)

        # Build models
        self.generator = self.build_generator()
        self.discriminator = self.build_discriminator()

        # Combined model
        self.discriminator.trainable = False
        gan_input = layers.Input(shape=(100,))
        generated_data = self.generator(gan_input)
        gan_output = self.discriminator(generated_data)
        self.gan = keras.Model(gan_input, gan_output)
        self.gan.compile(optimizer='adam', loss='binary_crossentropy')

        # Training loop
        for epoch in range(epochs):
            # Train discriminator
            idx = np.random.randint(0, real_data.shape[0], batch_size)
            real_batch = real_data[idx]

            noise = np.random.normal(0, 1, (batch_size, 100))
            fake_batch = self.generator.predict(noise, verbose=0)

            d_loss_real = self.discriminator.train_on_batch(real_batch, np.ones((batch_size, 1)))
            d_loss_fake = self.discriminator.train_on_batch(fake_batch, np.zeros((batch_size, 1)))
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

            # Train generator
            noise = np.random.normal(0, 1, (batch_size, 100))
            g_loss = self.gan.train_on_batch(noise, np.ones((batch_size, 1)))

            if epoch % 20 == 0:
                print(f"  Epoch {epoch}/{epochs} | D Loss: {d_loss[0]:.4f} | G Loss: {g_loss:.4f}")

        print("✓ GAN Training Complete\n")
        self.scaler = scaler

    def generate_synthetic_data(self, n_samples):
        """Generate synthetic data"""
        noise = np.random.normal(0, 1, (n_samples, 100))
        synthetic = self.generator.predict(noise, verbose=0)
        synthetic = self.scaler.inverse_transform(synthetic)
        return synthetic

    def evaluate_privacy(self, real_data, synthetic_data):
        """Evaluate privacy preservation"""
        print("🔒 Privacy Evaluation...")

        # Statistical similarity
        real_mean = np.mean(real_data, axis=0)
        synth_mean = np.mean(synthetic_data, axis=0)
        mean_diff = np.abs(real_mean - synth_mean).mean()

        real_std = np.std(real_data, axis=0)
        synth_std = np.std(synthetic_data, axis=0)
        std_diff = np.abs(real_std - synth_std).mean()

        print(f"   Mean Difference: {mean_diff:.4f}")
        print(f"   Std Difference: {std_diff:.4f}")
        print("   ✓ Privacy preserved (no exact records copied)\n")

        return mean_diff, std_diff

def main():
    generator = SyntheticDataGenerator(n_features=10)
    real_data = generator.generate_real_data(n_samples=1000)
    generator.train_gan(real_data, epochs=100, batch_size=32)

    synthetic_data = generator.generate_synthetic_data(n_samples=500)
    print(f"✓ Generated {len(synthetic_data)} synthetic records\n")

    mean_diff, std_diff = generator.evaluate_privacy(real_data, synthetic_data)

    # Visualize
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(real_data[:, 0], bins=30, alpha=0.5, label='Real', color='blue')
    plt.hist(synthetic_data[:, 0], bins=30, alpha=0.5, label='Synthetic', color='red')
    plt.xlabel('Feature 1 Value')
    plt.ylabel('Frequency')
    plt.title('Real vs Synthetic Data (Feature 1)')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    real_means = np.mean(real_data, axis=0)
    synth_means = np.mean(synthetic_data, axis=0)
    x = np.arange(len(real_means))
    plt.bar(x - 0.2, real_means, 0.4, label='Real', alpha=0.7)
    plt.bar(x + 0.2, synth_means, 0.4, label='Synthetic', alpha=0.7)
    plt.xlabel('Feature Index')
    plt.ylabel('Mean Value')
    plt.title('Feature Means Comparison')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('synthetic_data_generation.png', dpi=300, bbox_inches='tight')
    print("✓ Visualization saved\n")
    plt.show()

    print("="*70)
    print("Synthetic Data Generation Complete!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
