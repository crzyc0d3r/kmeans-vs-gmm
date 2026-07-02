# kmeans-vs-gmm

A runnable, measurable comparison of KMeans and Gaussian Mixture Models on
three synthetic datasets built specifically to break KMeans' assumptions.

## What it shows

GMMs are usefully thought of as a generalization of KMeans: instead of a
hard, distance-only assignment to the nearest centroid, a GMM learns each
cluster's full covariance and assigns membership probabilities. Three
limitations of KMeans fall out of that difference, and each dataset here
targets one:

| Dataset | KMeans assumption it breaks | What happens |
| --- | --- | --- |
| `anisotropic` | Clusters are globular / circular | KMeans slices oval clusters; GMM's full covariance fits them |
| `unequal_variance` | Distance to centroid decides membership | Points near the midline of a wide-vs-tight pair get mis-assigned by KMeans |
| `unequal_size` | Clusters have similar populations | KMeans is tempted to split the 500-point blob to balance against the 50-point one |

The script scores both models with Adjusted Rand Index against the known
labels, and prints a soft-assignment demo: for a boundary point, KMeans
returns an all-or-nothing cluster id while the GMM returns calibrated
membership probabilities.

## CODE MAP

| File | Responsibility |
| --- | --- |
| `datasets.py` | Three synthetic 2-D datasets (anisotropic, unequal variance, unequal size) with ground-truth labels |
| `compare.py` | Fits KMeans and `GaussianMixture` with matched settings; ARI scoring; soft vs hard assignment demo |
| `main.py` | CLI entry point: ARI table, boundary-point demo, `kmeans_vs_gmm.png` figure grid |

## Architecture

```mermaid
flowchart LR
    D[datasets.py<br/>3 adversarial datasets] --> C[compare.py<br/>KMeans + GMM fits]
    C --> S[ARI table + soft-assignment demo<br/>stdout]
    C --> F[kmeans_vs_gmm.png<br/>2 x 3 scatter grid]
```

## Run it

```bash
pip install -r requirements.txt
python main.py            # table + figure
python main.py --no-plot  # table only
```

Runs in a few seconds on CPU.

## References

- scikit-learn KMeans: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
- scikit-learn GaussianMixture (EM): https://scikit-learn.org/stable/modules/mixture.html
