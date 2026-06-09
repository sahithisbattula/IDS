import pandas as pd
import time
import numpy as np
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import layers, models, optimizers, regularizers
from tensorflow.keras.callbacks import EarlyStopping
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer


# Utility function to print results
def print_results(algorithm_name, accuracy, classification_rep, confusion_mat, elapsed_time=None):
    print(f"{algorithm_name} Detection Accuracy: {accuracy:.6f}")
    if elapsed_time is not None:
        print(f"Time Taken: {elapsed_time:.2f} seconds")
    print(f"{algorithm_name} Results:")
    print(classification_rep)
    print("Confusion Matrix:")
    print(confusion_mat)
    print("\n" + "=" * 50 + "\n")

# Preprocessing for sequence-based models
def preprocess_sequence_data(train_data, test_data, max_seq_length=300):
    label_encoder = LabelEncoder()
    train_data['label'] = label_encoder.fit_transform(train_data['label'])
    test_data['label'] = label_encoder.transform(test_data['label'])

    train_data['sys_call'] = train_data['sys_call'].apply(lambda x: list(map(int, x.split())))
    test_data['sys_call'] = test_data['sys_call'].apply(lambda x: list(map(int, x.split())))

    X_train = pad_sequences(train_data['sys_call'], maxlen=max_seq_length, padding='post', truncating='post')
    X_test = pad_sequences(test_data['sys_call'], maxlen=max_seq_length, padding='post', truncating='post')

    y_train = train_data['label'].values
    y_test = test_data['label'].values

    return X_train, X_test, y_train, y_test, label_encoder

# Preprocessing for vector-based models
def preprocess_vector_data(train_data, test_data, ngram_range=(2, 7)):
    # Convert lists in 'sys_call' to strings
    train_data['sys_call'] = train_data['sys_call'].apply(lambda x: " ".join(map(str, x)))
    test_data['sys_call'] = test_data['sys_call'].apply(lambda x: " ".join(map(str, x)))

    # Vectorize the system calls
    vectorizer = TfidfVectorizer(analyzer='word', ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(train_data['sys_call'])
    X_test = vectorizer.transform(test_data['sys_call'])

    # Encode labels
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_data['label'])
    y_test = label_encoder.transform(test_data['label'])

    return X_train, X_test, y_train, y_test, vectorizer, label_encoder

# CNN Model
def create_cnn_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    x = layers.Embedding(input_dim=5000, output_dim=32)(inputs)
    x = layers.Conv1D(64, kernel_size=5, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Conv1D(128, kernel_size=3, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation='relu',kernel_regularizer=regularizers.l2(0.01) )(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer=optimizers.Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Train CatBoost Model
def train_catboost(X_train, y_train, X_val, y_val):
    catboost_clf = CatBoostClassifier(
        iterations=500,
        depth=7,
        learning_rate=0.05,
        loss_function='Logloss',
        auto_class_weights="Balanced",
        early_stopping_rounds=50,
        verbose=0

    )
    catboost_clf.fit(X_train, y_train, eval_set=(X_val, y_val))
    return catboost_clf

# Train Random Forest Model
def train_random_forest(X_train, y_train, n_estimators=100):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    return model

def main():
    # File paths
    train_csv = 'train.csv'
    test_csv = 'test.csv'

    # Load datasets
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    # Oversample "Normal" class for balanced training data
    normal_data = train_df[train_df['label'] == 'Normal']
    attack_data = train_df[train_df['label'] == 'Attack']
    normal_data_oversampled = resample(normal_data, replace=True, n_samples=len(attack_data), random_state=42)
    balanced_train_data = pd.concat([normal_data_oversampled, attack_data]).sample(frac=1).reset_index(drop=True)

    # --------------------------- CNN Detection ---------------------------
    X_train_seq, X_test_seq, y_train_seq, y_test_seq, label_encoder_seq = preprocess_sequence_data(
        balanced_train_data, test_df
    )
    X_train_seq, X_val_seq, y_train_seq, y_val_seq = train_test_split(X_train_seq, y_train_seq, test_size=0.2, random_state=42)

    start_time = time.time()
    num_classes = len(label_encoder_seq.classes_)
    cnn_model = create_cnn_model((X_train_seq.shape[1],), num_classes)

    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    cnn_model.fit(
        X_train_seq, to_categorical(y_train_seq),
        validation_data=(X_val_seq, to_categorical(y_val_seq)),
        epochs=10,
        batch_size=64,
        callbacks=[early_stopping],
        verbose=0
    )
    # CNN Predictions
    cnn_predictions = cnn_model.predict(np.array(X_test_seq), verbose=0)
    cnn_predicted_labels = label_encoder_seq.inverse_transform(np.argmax(cnn_predictions, axis=1))
    cnn_predicted_labels_int = label_encoder_seq.transform(cnn_predicted_labels)  # Convert to integers

    # Evaluate CNN Model
    cnn_accuracy = accuracy_score(y_test_seq, cnn_predicted_labels_int)
    cnn_classification_rep = classification_report(
        y_test_seq, cnn_predicted_labels_int, target_names=label_encoder_seq.classes_
    )
    cnn_confusion_mat = confusion_matrix(y_test_seq, cnn_predicted_labels_int)
    print_results("CNN Detection", cnn_accuracy, cnn_classification_rep, cnn_confusion_mat, time.time() - start_time)

    # --------------------------- CatBoost Detection ---------------------------
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_seq, y_train_seq)

    start_time = time.time()
    catboost_model = train_catboost(X_train_smote, y_train_smote, X_val_seq, y_val_seq)
    catboost_predictions = catboost_model.predict(X_test_seq)
    catboost_accuracy = accuracy_score(y_test_seq, catboost_predictions)
    catboost_classification_rep = classification_report(y_test_seq, catboost_predictions, target_names=label_encoder_seq.classes_)
    catboost_confusion_mat = confusion_matrix(y_test_seq, catboost_predictions)
    print_results("CatBoost Detection", catboost_accuracy, catboost_classification_rep, catboost_confusion_mat, time.time() - start_time)

    # --------------------------- Random Forest Detection ---------------------------
    X_train_rf, X_test_rf, y_train_rf, y_test_rf, vectorizer_rf, label_encoder_rf = preprocess_vector_data(
        balanced_train_data, test_df
    )

    start_time = time.time()
    rf_model = train_random_forest(X_train_rf, y_train_rf)
    # Random Forest Predictions
    rf_predictions = rf_model.predict(X_test_rf)
    rf_predicted_labels = label_encoder_rf.inverse_transform(rf_predictions)  # Decode predictions to original labels

    # Convert classes to strings
    target_names = [str(label) for label in label_encoder_rf.classes_]

    # Evaluate Random Forest Model
    rf_accuracy = accuracy_score(y_test_rf, rf_predictions)
    rf_classification_rep = classification_report(y_test_rf, rf_predictions, target_names=target_names)
    rf_confusion_mat = confusion_matrix(y_test_rf, rf_predictions)
    print_results("Random Forest Detection", rf_accuracy, rf_classification_rep, rf_confusion_mat,
                  time.time() - start_time)


if __name__ == "__main__":
    main()
