# Extracting-Moore

Code for reproduction of the experiments of Extracting Moore Machines from Transformers using Queries and Counterexamples (IDA 2025).

# Install
These experiments use Python 3.12. To install, run the following from the root of this repository:

```shell
git clone https://github.com/tech-srl/lstar_extraction.git
pip install -r requirements.txt
```

# Experiments
All experiments can be found in `experiments`. The hyperparameters for each experiment can be found in their respective yaml file in `configs/`.
To run an experiment, use the following command:
```shell
python run_experiments.py <config_path>
```

For example, to train and extract a transformer with by training on only positive examples run:
```shell
python run_experiments.py configs/positive_only.yaml
```
By default, training metrics and results are logged to wandb.

# BibTeX

If you use this code, consider citing us:

```bibtex
@inproceedings{adriaensen2025extractingmoore,
	author = {Adriaensen, Rik and Maene, Jaron},
	title = {Extracting Moore Machines from Transformers Using Queries and Counterexamples},
	year = {2025},
	isbn = {978-3-031-91397-6},
	publisher = {Springer-Verlag},
	address = {Berlin, Heidelberg},
	url = {https://doi.org/10.1007/978-3-031-91398-3_31},
	doi = {10.1007/978-3-031-91398-3_31},
	abstract = {Fuelled by the popularity of the transformer architecture in deep learning, several works have investigated what formal languages a transformer can learn from data. Nonetheless, existing results remain hard to compare due to methodological differences. To address this, we construct finite state automata as high-level abstractions of transformers trained on regular languages using queries and counterexamples. Concretely, we extract Moore machines, as many training tasks used in literature can be mapped onto them. We demonstrate the usefulness of this approach by studying positive-only learning and the sequence accuracy measure in detail.},
	booktitle = {Advances in Intelligent Data Analysis XXIII: 23rd International Symposium on Intelligent Data Analysis, IDA 2025, Konstanz, Germany, May 7–9, 2025, Proceedings},
	pages = {419–431},
	numpages = {13},
	keywords = {Interpretability, Finite State Machines, Transformers}
}
```
