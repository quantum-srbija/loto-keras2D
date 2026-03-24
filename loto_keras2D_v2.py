"""        
=== System Information ===
Python version                 3.11.13        
macOS Apple                    Tahos 
Apple                          M1
"""


"""
bash

pip uninstall -y keras keras-core keras-tuner tensorflow tensorflow-macos tensorflow-metal
pip install tensorflow-macos keras
python3 -c "from keras.models import Sequential; print('✅ Radi!')"
"""


"""
Loto Skraceni Sistemi 
https://www.lotoss.info
ABBREVIATED LOTTO SYSTEMS
"""


"""
svih 4506 izvlacenja
30.07.1985.- 04.11.2025.
"""


import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras import optimizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
import tensorflow as tf

import os
import random

# -----------------------------
# 1️⃣ Set seed for reproducibility
# -----------------------------
SEED = 39
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------------
# 1️⃣ Load and preprocess data
# -----------------------------
df = pd.read_csv('/Users/4c/Desktop/GHQ/data/loto7_4584_k23.csv', header=None)


# Normalize the data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df.values)

# Split into train and test
train_size = int(len(scaled_data) * 0.8)
train, test = scaled_data[:train_size], scaled_data[train_size:]

# -----------------------------
# 2️⃣ Create dataset with look_back
# -----------------------------
def create_dataset(dataset, look_back=7):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back):
        a = dataset[i:i+look_back].flatten()  # flatten sequence
        dataX.append(a)
        dataY.append(dataset[i + look_back])
    return np.array(dataX), np.array(dataY)

look_back = 7
trainX, trainY = create_dataset(train, look_back)
testX, testY = create_dataset(test, look_back)

# -----------------------------
# 3️⃣ Build model
# -----------------------------
input_dim = trainX.shape[1]  # look_back * 7
model = Sequential()
model.add(Dense(128, activation='relu', input_shape=(input_dim,)))
model.add(Dropout(0.15))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(7, activation='linear'))  # linear for regression

model.compile(
    loss='mean_squared_error',
    optimizer=optimizers.Adam(learning_rate=0.0004),
    metrics=['mae']
)

# -----------------------------
# 4️⃣ Train model
# -----------------------------
callbacks = [
    EarlyStopping(monitor='val_loss', patience=45, restore_best_weights=True, min_delta=1e-7),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=12, min_lr=5e-7, verbose=1),
]

model.fit(trainX, trainY, epochs=1200, batch_size=24, verbose=1, validation_split=0.15, callbacks=callbacks)

# -----------------------------
# 5️⃣ Multi-prediction for stability
# -----------------------------
predictions = []
window_count = min(120, len(testX))
for i in range(window_count):  # više realnih test prozora umesto iste tačke
    pred_scaled = model.predict(testX[i].reshape(1, -1), verbose=0)
    pred = scaler.inverse_transform(pred_scaled)
    pred = np.clip(np.round(pred).astype(int)[0], 1, 39)
    predictions.append(pred)

# Aggregate predictions (mode of each number)
predicted_numbers = [int(np.bincount([p[i] for p in predictions], minlength=40).argmax()) for i in range(7)]

# -----------------------------
# 6️⃣ Show final predicted numbers
# -----------------------------
print()
print(f"The predicted next set of numbers is: {predicted_numbers}")
print()

# dodatni ispis za proveru kvaliteta
test_loss, test_mae = model.evaluate(testX, testY, verbose=0)
print(f"Test MSE: {test_loss:.8f} | Test MAE: {test_mae:.8f}")

# cuvanje v2 modela
model.save('loto_keras2D_v2.keras')
print('Saved model: loto_keras2D_v2.keras')

"""
Epoch 85/1200
  1/130 [..............................] - ETA: 0s - loss: 0.0101/130 [======================>.......] - ETA: 0s - loss: 0.0130/130 [==============================] - 0s 658us/step - loss: 0.0288 - mae: 0.1356 - val_loss: 0.0295 - val_mae: 0.1380 - lr: 1.2500e-05

The predicted next set of numbers is: 
[5, 10, 15, 20, 25, 30, 35]

Test MSE: 0.03138892 | Test MAE: 0.14292455
Saved model: loto_keras2D_v2.keras
"""







"""
python 3.11.13

keras-3.12.0 
 
tensorflow-macos-2.16.2

tensorboard-2.16.2 
tensorflow-2.16.2 
tensorflow-io-gcs-filesystem-0.37.1 
ml-dtypes-0.3.2
typing-extensions-4.15.0

numpy 1.26.4
"""



 
