
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from network import Autoencoder
import torch.optim as optim
from funcs import unpickle
import torch.nn as nn
import numpy as np
import torch
import time

def main():

    # Load CIFAR-10 batches
    print("Loading CIFAR-10 data...")
    data_batch_1 = unpickle("data/data_batch_1")
    data_batch_2 = unpickle("data/data_batch_2")
    data_batch_3 = unpickle("data/data_batch_3")
    data_batch_4 = unpickle("data/data_batch_4")
    data_batch_5 = unpickle("data/data_batch_5")
    data_test_batch = unpickle("data/test_batch")

    # Prepare numpy arrays
    print("Preparing data...")
    X_train = np.concatenate([
        data_batch_1[b"data"], data_batch_2[b"data"], data_batch_3[b"data"],
        data_batch_4[b"data"], data_batch_5[b"data"]
    ])
    X_test = data_test_batch[b"data"]

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test  = torch.tensor(X_test,  dtype=torch.float32)

    X_train = X_train.view(-1, 3, 32, 32)
    X_test  = X_test.view(-1, 3, 32, 32)

    X_train = X_train / 255.0
    X_test  = X_test  / 255.0
    mean = X_train.mean(dim=(0, 2, 3), keepdim=True)
    std  = X_train.std(dim=(0, 2, 3), keepdim=True)
    X_train = (X_train - mean) / std
    X_test  = (X_test  - mean) / std

    full_train = TensorDataset(X_train)
    val_size   = int(0.2 * len(full_train))
    train_size = len(full_train) - val_size
    
    train_set, val_set = random_split(full_train, [train_size, val_size])
    test_set = TensorDataset(X_test)

    batch_size = 128
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    autoencoder = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(autoencoder.parameters(), lr=1e-3)
    num_epochs = 50
    #criterion = nn.L1Loss()
    #optimizer = optim.Adam(autoencoder.parameters(), lr=1e-4)
    #num_epochs = 100

    start = time.time()
    for epoch in range(num_epochs):

        # train
        autoencoder.train()
        train_loss = 0.0

        for (x,) in train_loader:
            x = x.to(device)

            optimizer.zero_grad()
            x_hat = autoencoder(x)
            loss = criterion(x_hat, x)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)

        train_loss /= len(train_loader.dataset)

        # validate
        autoencoder.eval()
        val_loss = 0.0

        with torch.no_grad():
            for (x,) in val_loader:
                x = x.to(device)
                x_hat = autoencoder(x)
                loss = criterion(x_hat, x)
                val_loss += loss.item() * x.size(0)

        val_loss /= len(val_loader.dataset)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Recon Error: {train_loss:.4f} | "
            f"Val Recon Error: {val_loss:.4f}"
        )
    end = time.time()
    train_time = end - start

    print("Autoencoder training completed.")
    print(f"Training Time: {train_time} seconds")
    print("Test reconstruction error:")
    autoencoder.eval()
    test_loss = 0.0
    with torch.no_grad():
        for (x,) in test_loader:
            x = x.to(device)
            x_hat = autoencoder(x)
            loss = criterion(x_hat, x)
            test_loss += loss.item() * x.size(0)
    test_loss /= len(test_loader.dataset)
    print(f"Test Recon Error: {test_loss:.4f}")

    # PCA
    '''
    X_train_2 = X_train.view(-1, 3072).cpu().numpy()
    pca = PCA(n_components=128)
    pca.fit(X_train_2)
    X_test_2 = X_test[:20].view(-1, 3072).cpu().numpy()
    X_test_pca = pca.transform(X_test_2)
    X_test_inverse = pca.inverse_transform(X_test_pca)
    X_test_inverse = X_test_inverse.reshape(-1, 3, 32, 32)
    '''

    #compare 20 images from test set and their reconstructions - graftike apo llm 
    autoencoder.eval()
    images = X_test[:20].to(device)
    with torch.no_grad():
        recon = autoencoder(images)
        #recon = torch.tensor(X_test_inverse[:20], dtype=torch.float32).to(device)
    images = images.cpu()
    recon = recon.cpu()

    #denormalize
    images = images * std + mean
    recon  = recon  * std + mean
    images = torch.clamp(images, 0, 1)
    recon  = torch.clamp(recon, 0, 1)

    #plot
    fig, axes = plt.subplots(2, 20, figsize=(40, 4))

    for i in range(20):
        #original
        img = images[i].permute(1, 2, 0).numpy()
        axes[0, i].imshow(img)
        axes[0, i].axis("off")

        #reconstruction
        img_rec = recon[i].permute(1, 2, 0).numpy()
        axes[1, i].imshow(img_rec)
        axes[1, i].axis("off")

    #labels
    axes[0, 0].set_ylabel("Original", fontsize=12)
    axes[1, 0].set_ylabel("Reconstructed", fontsize=12)

    plt.suptitle("CIFAR-10: Original vs Reconstructed Images", fontsize=14)
    plt.tight_layout()
    plt.show()

    # KNN AND NC
    '''
    # KNN1 Classifier
    print('---------------------------------')
    print('KNN1 Classifier')

    # Initialize the KNN1 classifier
    knn1 = KNeighborsClassifier(n_neighbors=1)

    # Train the KNN1 classifier
    start = time.time()
    knn1.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the KNN1 classifier
    start = time.time()
    train_score = knn1.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the KNN1 classifier
    start = time.time()
    test_score = knn1.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the KNN1 classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')




    # KNN3 Classifier
    print('---------------------------------')
    print('KNN3 Classifier')

    # Initialize the KNN3 classifier
    knn3 = KNeighborsClassifier(n_neighbors=3)

    # Train the KNN3 classifier
    start = time.time()
    knn3.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the KNN3 classifier
    start = time.time()
    train_score = knn3.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the KNN3 classifier
    start = time.time()
    test_score = knn3.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the KNN3 classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')



    # NC Classifier
    print('---------------------------------')
    print('NC Classifier')

    # Initialize the NC classifier
    nc = NearestCentroid()

    # Train the NC classifier
    start = time.time()
    nc.fit(X_train, y_train)
    end = time.time()
    train_time = end - start
    print(f"Training Time: {train_time} seconds")

    # Train score for the NC classifier
    start = time.time()
    train_score = nc.score(X_train, y_train)
    end = time.time()
    trainscore_time = end - start
    print(f"Train Score Calculation Time: {trainscore_time} seconds")

    # Test score for the NC classifier
    start = time.time()
    test_score = nc.score(X_test, y_test)
    end = time.time()
    testscore_time = end - start
    print(f"Test Score Calculation Time: {testscore_time} seconds")

    # Print scores for the NC classifier
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print('---------------------------------')




    # Calculate and display the mean image for the 'cat' category
    X_train2 = np.concatenate([b[b'data'] for b in [data_batch_1, data_batch_2, data_batch_3, data_batch_4, data_batch_5, data_test_batch]])
    y_train2 = np.concatenate([b[b'labels'] for b in [data_batch_1, data_batch_2, data_batch_3, data_batch_4, data_batch_5, data_test_batch]])
    cat_images = X_train2[np.array(y_train2) == 3]
    cat_mean = np.mean(cat_images, axis=0)
    cat_mean_image = cat_mean.reshape(3, 32, 32).transpose(1, 2, 0) / 255.0
    plt.imshow(cat_mean_image)
    plt.title("Μέση εικόνα για την κατηγορία 'cat'")
    plt.axis('off')
    plt.savefig("mean_cat.png", bbox_inches='tight', pad_inches=0)
    plt.show()
    '''

main()