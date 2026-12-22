# Dataset cache

`python adult_data.py` downloads the official UCI Adult archive into this directory and verifies its SHA-256. The archive is excluded from Git. The loader reads the original `adult.data` and `adult.test` splits directly from the archive.

Source: [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult), [DOI](https://doi.org/10.24432/C5XW20), CC BY 4.0.
