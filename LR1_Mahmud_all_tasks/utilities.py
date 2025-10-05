import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def visualize_classifier(classifier, X, y, title="Decision boundaries"):
    # Create color maps
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF', '#FFF2AA', '#FFDDEE', '#DDEEFF'])
    cmap_bold  = ['#FF0000', '#00AA00', '#0000FF', '#996600', '#990066', '#006699']

    # Train if not already
    try:
        getattr(classifier, "classes_")
    except Exception:
        classifier.fit(X, y)

    # Mesh grid
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                         np.linspace(y_min, y_max, 500))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = classifier.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(7, 5))
    plt.pcolormesh(xx, yy, Z, shading='auto', cmap=cmap_light)

    # Plot also the training points
    classes = np.unique(y)
    for idx, cls in enumerate(classes):
        pts = X[y == cls]
        plt.scatter(pts[:, 0], pts[:, 1], edgecolor='k', s=45, label=f"class {int(cls)}",
                    c=cmap_bold[idx % len(cmap_bold)])

    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend(loc="best")
    plt.tight_layout()
    # Save a PNG next to the caller working directory if possible
    try:
        plt.savefig("decision_boundaries.png", dpi=150)
    except Exception:
        pass
    plt.show()
