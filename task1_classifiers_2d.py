from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Import classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# Load Iris dataset
iris = load_iris()
X = iris.data[:, 2:]  # Petal Length (x2), Petal Width (x3)
y = iris.target
feature_names = ['Petal Length', 'Petal Width']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define classifiers with different settings
classifiers = [
    ('Logistic Regression (REF features)', 
     LogisticRegression(max_iter=200, C=1.0, random_state=42)),
    ('Logistic Regression (Limited features)', 
     LogisticRegression(max_iter=200, C=0.1, random_state=42)),
    ('Logistic Regression (Gamma features)', 
     LogisticRegression(max_iter=200, C=10.0, random_state=42)),
    ('SVM Classifier', 
     SVC(kernel='linear', probability=True, random_state=42))
]

# Colors from the image - gradient from light to dark
class_colors = [
    ['#FFCCCC', '#FF6666', '#CC0000'],  # Class 0: Light Red to Dark Red
    ['#CCE5FF', '#66B2FF', '#0066CC'],  # Class 1: Light Blue to Dark Blue
    ['#CCFFCC', '#66FF66', '#00CC00']   # Class 2: Light Green to Dark Green
]

class_names = ['Class 0: Setosa', 'Class 1: Versicolor', 'Class 2: Virginica']

# Create grid for plotting
x_min, x_max = X[:, 0].min() - 0.8, X[:, 0].max() + 0.8
y_min, y_max = X[:, 1].min() - 0.8, X[:, 1].max() + 0.8
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.03),
                     np.arange(y_min, y_max, 0.03))

# Create figure - bigger for more detail
fig = plt.figure(figsize=(18, 15))

# Create grid layout: 4 classifiers × (3 probability + 1 decision) = 16 plots
for row_idx, (clf_name, clf) in enumerate(classifiers):
    # Train classifier
    clf.fit(X_train, y_train)
    
    # Get probabilities
    probs = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])
    probs = probs.reshape(xx.shape[0], xx.shape[1], 3)
    
    # Get max class for decision regions
    max_class = np.argmax(probs, axis=2)
    
    # Plot 3 probability maps for this classifier
    for col_idx in range(3):
        # Create subplot position
        ax_prob = plt.subplot(4, 4, row_idx * 4 + col_idx + 1)
        prob_map = probs[:, :, col_idx]
        
        # Create custom colormap with gradient
        colors_for_class = class_colors[col_idx]
        cmap = mcolors.LinearSegmentedColormap.from_list(
            f'gradient_{col_idx}', colors_for_class, N=256)
        
        # Plot probability with contourf for smooth gradient
        contour = ax_prob.contourf(xx, yy, prob_map, 
                                  levels=np.linspace(0, 1, 21), 
                                  cmap=cmap, alpha=0.85)
        
        # Plot all data points with proper coloring
        scatter = ax_prob.scatter(X[:, 0], X[:, 1], c=y, 
                                 cmap=mcolors.ListedColormap(['#FF6666', '#66B2FF', '#66FF66']),
                                 edgecolor='black', s=50, alpha=0.9, linewidth=0.5)
        
        # Add probability contours
        ax_prob.contour(xx, yy, prob_map, levels=[0.25, 0.5, 0.75], 
                       colors=['white', 'white', 'white'], 
                       linewidths=0.8, linestyles='--', alpha=0.6)
        
        # Set titles and labels
        if row_idx == 0:
            ax_prob.set_title(f'Probability (Class {col_idx})', 
                             fontsize=12, fontweight='bold', pad=12)
        
        # Add axis labels for bottom row
        if row_idx == 3:
            ax_prob.set_xlabel(feature_names[0], fontsize=10)
        if col_idx == 0:
            ax_prob.set_ylabel(feature_names[1], fontsize=10)
        
        # Add grid for better readability
        ax_prob.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
        
        # Add colorbar for each plot
        cbar = plt.colorbar(contour, ax=ax_prob, shrink=0.8)
        cbar.set_label('Probability', fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    
    # Plot max class decision region (4th column)
    ax_decision = plt.subplot(4, 4, row_idx * 4 + 4)
    
    # Create decision region plot
    decision_cmap = mcolors.ListedColormap(['#FF6666', '#66B2FF', '#66FF66'])
    im = ax_decision.contourf(xx, yy, max_class, 
                             levels=[-0.5, 0.5, 1.5, 2.5], 
                             cmap=decision_cmap, alpha=0.7)
    
    # Plot data points
    scatter = ax_decision.scatter(X[:, 0], X[:, 1], c=y,
                                 cmap=decision_cmap,
                                 edgecolor='black', s=60, 
                                 alpha=1.0, linewidth=1.0)
    
    # Add decision boundaries
    ax_decision.contour(xx, yy, max_class, levels=[0.5, 1.5], 
                       colors=['black', 'black'], 
                       linewidths=2.0, linestyles='-', alpha=0.8)
    
    # Calculate accuracy
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    
    # Set title with classifier name and accuracy
    ax_decision.set_title(f'{clf_name.split("(")[0]}\n(Train: {train_acc:.3f}, Test: {test_acc:.3f})', 
                         fontsize=11, fontweight='bold', pad=10)
    
    # Add axis labels
    if row_idx == 3:
        ax_decision.set_xlabel(feature_names[0], fontsize=10)
    ax_decision.set_ylabel(feature_names[1], fontsize=10)
    
    # Add grid
    ax_decision.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)

# Add overall legend at the bottom
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#FF6666', edgecolor='black', label='Class 0: Setosa'),
    Patch(facecolor='#66B2FF', edgecolor='black', label='Class 1: Versicolor'),
    Patch(facecolor="#66FF66", edgecolor='black', label='Class 2: Virginica'),
]

fig.legend(handles=legend_elements, loc='lower center', 
           ncol=3, fontsize=11, frameon=True, framealpha=0.9,
           bbox_to_anchor=(0.5, -0.02))

# Add text description at the bottom
fig.text(0.5, -0.05, 
         'Visualization of classification probability and decision regions for different classifiers\n'
         'Each row shows a different classifier, columns show: (1) Class 0 probability, (2) Class 1 probability, '
         '(3) Class 2 probability, (4) Max class decision regions',
         ha='center', fontsize=10, style='italic')

# Adjust layout with more spacing
plt.subplots_adjust(left=0.06, right=0.98, bottom=0.10, top=0.93, 
                    hspace=0.30, wspace=0.25)

# Save high-quality image
plt.savefig('task1_detailed_gradient.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Saved: task1_detailed_gradient.png")
plt.show()