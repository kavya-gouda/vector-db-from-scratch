"""25 sample documents with topic tags.

Deliberate details used by the tutorial:
  * the Thor/mitochondria comics document is a good vector match for a biology
    question, so only a metadata filter can exclude it;
  * exactly one document is tagged "music";
  * no document is tagged "astrology".
"""

_ROWS = [
    # bio
    ("bio", "The mitochondria is the powerhouse of the cell."),
    ("bio", "During aerobic respiration, mitochondria produce ATP through the electron transport chain."),
    ("bio", "Mitochondria contain their own DNA, a remnant of their ancient bacterial origins."),
    ("bio", "Mitochondrial dysfunction has been linked to neurodegenerative diseases."),
    ("bio", "Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen."),
    # food
    ("food", "The tangy flavour of sourdough bread comes from acetic and lactic acid."),
    ("food", "Sourdough fermentation relies on wild yeast and lactic acid bacteria."),
    ("food", "The Maillard reaction between amino acids and reducing sugars browns seared meat."),
    ("food", "Caramelisation occurs when sugar is heated above about 170 degrees Celsius."),
    ("food", "Fresh pasta dough is made from flour and eggs and needs to rest before rolling."),
    # comics
    ("comics", "Tony Stark's alter ego Iron Man wields a powered exoskeleton armed with repulsors."),
    ("comics", "Peter Parker gained super-strength, wall-crawling, and a precognitive spider-sense."),
    ("comics", "Bruce Banner involuntarily transforms into the Hulk when his adrenaline spikes."),
    ("comics", "Thor's mitochondria-rich muscle fibres make him a biological powerhouse."),
    ("comics", "Like Peter Parker's cells constantly regenerating thanks to his spider bite, Wolverine heals rapidly."),
    # ml
    ("ml", "Transformers replaced recurrent networks for most sequence tasks."),
    ("ml", "The self-attention mechanism in transformers allows each token to weigh every other token."),
    ("ml", "Gradient descent updates model weights in the direction that reduces the loss."),
    ("ml", "Overfitting happens when a model memorises training data instead of learning general patterns."),
    ("ml", "Embeddings map words and sentences to dense vectors where similar meanings sit close together."),
    # code
    ("code", "Rust enforces memory safety without a garbage collector by using ownership and borrowing."),
    ("code", "Python's global interpreter lock prevents multiple threads executing bytecode at once."),
    ("code", "A hash map offers average constant-time lookups by hashing keys into buckets."),
    ("code", "Git stores history as a graph of immutable commit objects."),
    # music
    ("music", "In classical music, a fugue is a contrapuntal composition in which a theme is imitated across voices."),
]

DOCS = [text for _, text in _ROWS]
META = [{"topic": topic} for topic, _ in _ROWS]

assert len(DOCS) == len(META) == 25
