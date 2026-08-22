# Data directory

The BreakHis dataset is intentionally excluded from version control. Place it at:

```text
BreakHis - Breast Cancer Histopathological Database/
  dataset_cancer_v1/dataset_cancer_v1/classificacao_binaria/
```

The application reads the relative location from `config/config.yaml`. Generated
images, previews, manifests, checkpoints, and experiment outputs are local runtime
artifacts and must not contain patient-identifiable information.

Only schema examples or small, explicitly de-identified documentation artifacts
belong in Git. Do not commit the raw dataset or trained weights.
