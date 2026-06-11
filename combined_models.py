import numpy as np
import builtins
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import norm as sparse_norm


def _ensure_fitted(model, model_name):
	required_attrs = ["vocab", "vocab_index", "class_vecs"]
	missing = [attr for attr in required_attrs if not hasattr(model, attr)]
	if missing:
		raise ValueError(
			f"{model_name} is not fitted. Missing attributes: {missing}. "
			"Fit the model before using fusion/ensemble."
		)


def _safe_l2_normalize(vec):
	vec_norm = sparse_norm(vec)
	if vec_norm == 0:
		return vec
	return vec / vec_norm


def _project_vector_to_vocab(source_vec, source_vocab, target_index):
	if source_vec.shape[0] != 1:
		source_vec = source_vec.reshape(1, -1)

	source_vocab_index = {word: idx for idx, word in enumerate(source_vocab)}
	source_coo = source_vec.tocoo()

	rows = []
	cols = []
	data = []

	reverse_source = {v: k for k, v in source_vocab_index.items()}

	for _, source_col, value in zip(source_coo.row, source_coo.col, source_coo.data):
		word = reverse_source.get(source_col)
		if word is None:
			continue
		target_col = target_index[word]
		rows.append(0)
		cols.append(target_col)
		data.append(float(value))

	return csr_matrix((data, (rows, cols)), shape=(1, len(target_index)))


def _model_scores(model, ts):
	vec = model.transform(ts)
	scores = {}
	for label, class_vec in model.class_vecs.items():
		score = vec.dot(class_vec)[0, 0]
		scores[label] = float(score)
	return scores


class FusedVSMModel:
	"""
	VSM fusion model built from two fitted VSM models.

	The model uses a merged vocabulary (union of vocabularies) and merged class
	vectors. Predictions are computed in the merged vocabulary space.
	"""

	def __init__(self, model_1, model_2, model_1_weight=0.5, model_2_weight=0.5):
		_ensure_fitted(model_1, "model_1")
		_ensure_fitted(model_2, "model_2")

		self.model_1 = model_1
		self.model_2 = model_2
		self.model_1_weight = float(model_1_weight)
		self.model_2_weight = float(model_2_weight)

		if self.model_1_weight < 0 or self.model_2_weight < 0:
			raise ValueError("Model weights must be non-negative.")
		if (self.model_1_weight + self.model_2_weight) == 0:
			raise ValueError("At least one weight must be > 0.")

		self.vocab = sorted(set(model_1.vocab).union(set(model_2.vocab)))
		self.vocab_index = {w: i for i, w in enumerate(self.vocab)}

		self.classes = sorted(set(model_1.class_vecs.keys()).union(set(model_2.class_vecs.keys())))
		self.class_vecs = self._build_merged_class_vectors()

	def _build_merged_class_vectors(self):
		merged = {}
		zero = csr_matrix((1, len(self.vocab)))

		for c in self.classes:
			if c in self.model_1.class_vecs:
				v1 = _project_vector_to_vocab(self.model_1.class_vecs[c].T, self.model_1.vocab, self.vocab_index)
			else:
				v1 = zero

			if c in self.model_2.class_vecs:
				v2 = _project_vector_to_vocab(self.model_2.class_vecs[c].T, self.model_2.vocab, self.vocab_index)
			else:
				v2 = zero

			v = self.model_1_weight * v1 + self.model_2_weight * v2
			v = _safe_l2_normalize(v)
			merged[c] = v.T

		return merged

	def transform(self, ts):
		vec_1 = _project_vector_to_vocab(self.model_1.transform(ts), self.model_1.vocab, self.vocab_index)
		vec_2 = _project_vector_to_vocab(self.model_2.transform(ts), self.model_2.vocab, self.vocab_index)

		vec = self.model_1_weight * vec_1 + self.model_2_weight * vec_2
		return _safe_l2_normalize(vec)

	def predict(self, ts):
		vec = self.transform(ts)
		best_label = None
		best_score = -np.inf

		for c, class_vec in self.class_vecs.items():
			score = vec.dot(class_vec)[0, 0]
			if score > best_score:
				best_score = score
				best_label = c

		return best_label


def fuse_vocabularies(model_1, model_2, model_1_weight=0.5, model_2_weight=0.5):
	"""
	Build a fused VSM model from two fitted models by merging vocabularies.

	Parameters
	----------
	model_1, model_2
		Two fitted VSM-like models exposing `vocab`, `class_vecs` and `transform`.
		Intended usage: model_1=SAXVSM, model_2=ALSAXVSM.
	model_1_weight, model_2_weight : float
		Non-negative weights used to merge vectors.
	"""
	return FusedVSMModel(
		model_1=model_1,
		model_2=model_2,
		model_1_weight=model_1_weight,
		model_2_weight=model_2_weight,
	)


class SAXALSAXVSMEnsemble:
	"""
	Ensemble classifier between SAXVSM and ALSAXVSM.

	- `soft` strategy: weighted average of class cosine scores.
	- `hard` strategy: weighted vote of predicted labels.
	"""

	def __init__(self, sax_model, alsax_model, sax_weight=0.5, alsax_weight=0.5, strategy="soft"):
		self.sax_model = sax_model
		self.alsax_model = alsax_model
		self.sax_weight = float(sax_weight)
		self.alsax_weight = float(alsax_weight)
		self.strategy = strategy

		if self.sax_weight < 0 or self.alsax_weight < 0:
			raise ValueError("Weights must be non-negative.")
		if (self.sax_weight + self.alsax_weight) == 0:
			raise ValueError("At least one weight must be > 0.")
		if self.strategy not in {"soft", "hard"}:
			raise ValueError("strategy must be either 'soft' or 'hard'.")

	def fit(self, X, y):
		# SAXVSM.fit(X, y)
		self.sax_model.fit(X, y)

		# ALSAXVSM.fit(y) because training X is already provided at model creation.
		self.alsax_model.fit(y)
		return self

	def predict(self, ts):
		sax_pred = self.sax_model.predict(ts)
		alsax_pred = self.alsax_model.predict(ts)

		if self.strategy == "hard":
			votes = {}
			votes[sax_pred] = votes.get(sax_pred, 0.0) + self.sax_weight
			votes[alsax_pred] = votes.get(alsax_pred, 0.0) + self.alsax_weight
			return builtins.max(votes.items(), key=lambda x: x[1])[0]

		sax_scores = _model_scores(self.sax_model, ts)
		alsax_scores = _model_scores(self.alsax_model, ts)
		all_classes = set(sax_scores.keys()).union(set(alsax_scores.keys()))

		fused_scores = {}
		for c in all_classes:
			fused_scores[c] = (
				self.sax_weight * sax_scores.get(c, 0.0)
				+ self.alsax_weight * alsax_scores.get(c, 0.0)
			)

		return builtins.max(fused_scores.items(), key=lambda x: x[1])[0]

	def predict_batch(self, X):
		return np.array([self.predict(ts) for ts in X])

	def build_fused_model(self):
		_ensure_fitted(self.sax_model, "sax_model")
		_ensure_fitted(self.alsax_model, "alsax_model")

		return fuse_vocabularies(
			self.sax_model,
			self.alsax_model,
			model_1_weight=self.sax_weight,
			model_2_weight=self.alsax_weight,
		)
