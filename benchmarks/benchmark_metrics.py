import numpy as np

# Allow ASV to compare against revisions predating skimage2.
try:
    from skimage2 import metrics
except ModuleNotFoundError as error:
    if error.name != "skimage2":
        raise
    from skimage import metrics


class SetMetricsSuite:
    shape = (6, 6)
    coords_a = np.zeros(shape, dtype=bool)
    coords_b = np.zeros(shape, dtype=bool)

    def setup(self):
        points_a = (1, 0)
        points_b = (5, 2)
        self.coords_a[points_a] = True
        self.coords_b[points_b] = True

    def time_hausdorff_distance(self):
        metrics.hausdorff_distance(self.coords_a, self.coords_b)

    def time_modified_hausdorff_distance(self):
        metrics.hausdorff_distance(self.coords_a, self.coords_b, method="modified")

    def time_hausdorff_pair(self):
        metrics.hausdorff_pair(self.coords_a, self.coords_b)
