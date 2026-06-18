# Limitations and responsible use

This project is an educational PyTorch exercise based on the CelebA `Male` attribute.
It should not be used as a real-world system to infer gender or identity from faces.

Important limitations:

- The labels come from the dataset annotation schema and reduce appearance to a binary attribute.
- The model is trained on a small subset and can learn dataset-specific visual patterns.
- Predictions can be wrong, biased or unstable on images outside the dataset distribution.
- The project is useful for learning CNN training pipelines, not for making decisions about real people.
