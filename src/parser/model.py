import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Embedding, Flatten, Concatenate, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2

import numpy as np
from .algorithm import Sample, ArcEager, Transition

class ParserMLP:
    """
    A Multi-Layer Perceptron (MLP) class for a dependency parser, using TensorFlow and Keras.

    This class implements a neural network model designed to predict transitions in a dependency 
    parser. It utilizes the Keras Functional API, which is more suited for multi-task learning scenarios 
    like this one. The network is trained to map parsing states to transition actions, facilitating 
    the parsing process in natural language processing tasks.

    Attributes:
        word_emb_dim (int): Dimensionality of the word embeddings. Defaults to 100.
        hidden_dim (int): Dimension of the hidden layer in the neural network. Defaults to 64.
        epochs (int): Number of training epochs. Defaults to 1.
        batch_size (int): Size of the batches used in training. Defaults to 64.

    Methods:
        train(training_samples, dev_samples): Trains the MLP model using the provided training and 
            development samples. It maps these samples to IDs that can be processed by an embedding 
            layer and then calls the Keras compile and fit functions.

        evaluate(samples): Evaluates the performance of the model on a given set of samples. The 
            method aims to assess the accuracy in predicting both the transition and dependency types, 
            with expected accuracies ranging between 75% and 85%.

        run(sents): Processes a list of sentences (tokens) using the trained model to perform dependency 
            parsing. This method implements the vertical processing of sentences to predict parser 
            transitions for each token.

        Apart from the original functions, we implemented some methods used in the Parser (build_vocab, vectorize_sample, prepare_data and build_model) 
    """
    def __init__(self, word_emb_dim=100, pos_emb_dim=20, hidden_dim=64, epochs=5, batch_size=64, order=1, model_version=2):
        """
        Initializes the ParserMLP class with the specified dimensions and training parameters.

        Parameters:
            word_emb_dim (int): The dimensionality of the word embeddings.
            hidden_dim (int): The size of the hidden layer in the MLP.
            epochs (int): The number of epochs for training the model.
            batch_size (int): The batch size used during model training.
        """
        self.word_emb_dim = word_emb_dim
        self.pos_emb_dim = pos_emb_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.order = order
        self.model_version = model_version

        # Estos vocabularios se construirán a partir de los samples de entrenamiento.
        self.form_vocab = {}         # Para las palabras (forms)
        self.upos_vocab = {}         # Para las etiquetas UPOS
        self.transition_vocab = {}   # Para las acciones: SHIFT, REDUCE, LEFT-ARC, RIGHT-ARC
        self.deprel_vocab = {}       # Para las relaciones de dependencia (deprels)

        # Usamos 2 tokens del stack y 2 del buffer.
        
        # Input size según el grado de las características usadas:
        if self.order == 1:
            # 2 (stack) + 2 (buffer)
            self.num_word_positions = 4 # Las primeras 4 features (palabras) 
            self.num_pos_positions = 4 # Las siguientes 4 features (UPOS)
        elif self.order == 2:
            self.num_word_positions = 10  # 4 + 6
            self.num_pos_positions = 10
        elif self.order == 3:
            self.num_word_positions = 14  # 4 + 6 + 4
            self.num_pos_positions = 14
        else:
            raise ValueError("Order must be 1, 2, or 3.")
        
        
        self.model = None

    def build_vocab(self, samples):
        """
        Builds the vocabularies for forms, UPOS tags, transition actions, and dependency relations.

        This function processes a list of training samples to extract unique values for:
        - Word forms (token forms from stack and buffer positions)
        - UPOS (universal part-of-speech) tags
        - Transition actions (SHIFT, REDUCE, LEFT-ARC, RIGHT-ARC)
        - Dependency relations (labels used in arcs)

        The function then assigns an integer index to each unique item, creating the following vocabularies:
        - self.form_vocab: word form -> index (includes '<PAD>' as 0)
        - self.upos_vocab: UPOS tag -> index (includes '<PAD>' as 0)
        - self.transition_vocab: action -> index
        - self.deprel_vocab: dependency label -> index
        """
        forms = set()
        upos = set()
        transitions = set()
        deprels = set()
        for sample in samples:
            feats = sample.state_to_feats(order=self.order, nbuffer_feats=2, nstack_feats=2)  # Devuelve 8, 20 o 28 elementos.
            
            half = len(feats) // 2
            for token in feats[:half]:     # primera mitad = palabras
                forms.add(token)
            for token in feats[half:]:     # Segunda mitad = UPOS
                upos.add(token)
            transitions.add(sample.transition.action)
            if sample.transition.action in ["LEFT-ARC", "RIGHT-ARC"]:
                if sample.transition.dependency is not None:
                    deprels.add(sample.transition.dependency)
            else:
                deprels.add("NONE")
        self.form_vocab = {w: idx+1 for idx, w in enumerate(sorted(forms))}
        self.form_vocab["<PAD>"] = 0

        self.upos_vocab = {tag: idx+1 for idx, tag in enumerate(sorted(upos))}
        self.upos_vocab["<PAD>"] = 0

        self.transition_vocab = {act: idx for idx, act in enumerate(sorted(transitions))}
        self.deprel_vocab = {rel: idx for idx, rel in enumerate(sorted(deprels))}
        

    def vectorize_sample(self, sample):
        """
        Converts a Sample into numerical indices using the specified order features.

        Calls the sample's state_to_feats method with the chosen order and splits the returned list into:
        - Word features (first half)
        - UPOS features (second half)

        Returns:
            tuple: (word_indices, pos_indices, action_idx, rel_idx)
                - word_indices: list of length self.num_word_positions
                - pos_indices: list of length self.num_pos_positions
                - action_idx: integer index for the transition action
                - rel_idx: integer index for the dependency relation (0 if not applicable)
        """
        feats = sample.state_to_feats(order=self.order, nbuffer_feats=2, nstack_feats=2)
        total_feats = len(feats)
        half = total_feats // 2
        word_feats = feats[:half] # 4, 10, 14
        pos_feats = feats[half:] # 4, 10, 14
        word_indices = [self.form_vocab.get(w, 0) for w in word_feats]
        pos_indices = [self.upos_vocab.get(p, 0) for p in pos_feats]
        action_idx = self.transition_vocab.get(sample.transition.action, 0)
        if sample.transition.action in ["LEFT-ARC", "RIGHT-ARC"]:
            rel_idx = self.deprel_vocab.get(sample.transition.dependency, 0)
        else:
            rel_idx = 0

        return word_indices, pos_indices, action_idx, rel_idx

    def prepare_data(self, samples):
        """
        Prepares input and target data from a list of Samples using features of the specified order.

        For each sample, extracts features using state_to_feats with the chosen order, converts them
        to indices, and organizes them into:
            - X_words: shape (num_samples, self.num_word_positions)
            - X_pos: shape (num_samples, self.num_pos_positions)
        Also extracts target labels for transition action and dependency relation.

        Returns:
            tuple:
                - X_inputs (list[np.ndarray]): [X_words, X_pos]
                - y (list[np.ndarray]): [y_actions, y_deprels]
        """
        X_words = []
        X_pos = []
        y_actions = []
        y_deprels = []
        for sample in samples:
            w_idx, p_idx, a_idx, d_idx = self.vectorize_sample(sample)
            X_words.append(w_idx)
            X_pos.append(p_idx)
            y_actions.append(a_idx)
            y_deprels.append(d_idx)
        X_words = np.array(X_words)  # Shape: (num_samples, self.num_word_positions)
        X_pos = np.array(X_pos)      # Shape: (num_samples, self.num_pos_positions)
        y_actions = np.array(y_actions)
        y_deprels = np.array(y_deprels)
        return [X_words, X_pos], [y_actions, y_deprels]


    def build_model(self):
        """
        Builds an enhanced neural network model for dependency parsing using features of the specified order.

        This model includes deeper layers, gradual dimensionality reduction, and stronger regularization to
        better capture complex feature interactions, especially for higher-order features.

        Inputs:
        - word_input: shape (None, self.num_word_positions)
        - pos_input: shape (None, self.num_pos_positions)

        Outputs:
        - action_output: predicts the parsing transition (e.g., SHIFT, LEFT-ARC)
        - rel_output: predicts the dependency relation (if ARC)
        """

        # Input
        word_input = Input(shape=(self.num_word_positions,), dtype=tf.int32, name="word_input")
        pos_input = Input(shape=(self.num_pos_positions,), dtype=tf.int32, name="pos_input")

        # En algunos casos al ejecutar en distintas máquinas sale un error out-of-bound del vocabulario, por lo que añadimos
        # input_dim+1 para evitarlo. NO afecta al resultado del modelo
        vocab_size_words = len(self.form_vocab) +1
        vocab_size_pos = len(self.upos_vocab) +1

        if self.model_version == 1:
            # Model 1: Initial simple architecture (128 -> 64, no batch norm, no dropout, no l2)
            word_emb = Embedding(input_dim=vocab_size_words,
                                output_dim=self.word_emb_dim)(word_input)
            
            pos_emb = Embedding(input_dim=vocab_size_pos,
                                output_dim=self.pos_emb_dim)(pos_input)

            word_flat = Flatten()(word_emb)
            pos_flat = Flatten()(pos_emb)

            x = Concatenate()([word_flat, pos_flat])

            x = Dense(128, activation='relu')(x)
            x = Dense(64, activation='relu')(x)
        else:
            # Model 2: Enhanced architecture (256 -> 128 -> 64 with batch norm, dropout, l2)
            reg = 1e-5

            word_emb = Embedding(input_dim=vocab_size_words,
                                output_dim=self.word_emb_dim,
                                embeddings_regularizer=l2(reg))(word_input)
            
            pos_emb = Embedding(input_dim=vocab_size_pos,
                                output_dim=self.pos_emb_dim,
                                embeddings_regularizer=l2(reg))(pos_input)

            word_flat = Flatten()(word_emb)
            pos_flat = Flatten()(pos_emb)

            x = Concatenate()([word_flat, pos_flat])  # Entrada fusionada

            x = Dense(self.hidden_dim * 4, activation='relu', kernel_regularizer=l2(reg))(x)
            x = BatchNormalization()(x)
            x = Dropout(0.4)(x)

            x = Dense(self.hidden_dim * 2, activation='relu', kernel_regularizer=l2(reg))(x)
            x = BatchNormalization()(x)
            x = Dropout(0.3)(x)

            x = Dense(self.hidden_dim, activation='relu', kernel_regularizer=l2(reg))(x)
            x = BatchNormalization()(x)
            x = Dropout(0.2)(x)


        # Outputs
        action_output = Dense(len(self.transition_vocab), activation='softmax', name="action_output")(x)
        rel_output = Dense(len(self.deprel_vocab), activation='softmax', name="rel_output")(x)


        # Modelo
        self.model = tf.keras.Model(inputs=[word_input, pos_input], outputs=[action_output, rel_output])
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss={
                'action_output': 'sparse_categorical_crossentropy',
                'rel_output': 'sparse_categorical_crossentropy'
            },
            metrics={
                'action_output': 'accuracy',
                'rel_output': 'accuracy'
            }
        )

        self.model.summary()


        
    def train(self, training_samples, dev_samples):
        
        """
        Trains the MLP model using the provided training and development samples.

        This method prepares the training data by mapping samples to IDs suitable for 
        embedding layers and then proceeds to compile and fit the Keras model.

        Parameters:
            training_samples (list[Sample]): A list of training samples for the parser.
            dev_samples (list[Sample]): A list of development samples used for model validation.

        """
        self.build_vocab(training_samples)
        X_train, y_train = self.prepare_data(training_samples)
        X_dev, y_dev = self.prepare_data(dev_samples)

        self.build_model()

        self.model.fit(X_train, y_train, validation_data=(X_dev, y_dev),
                    epochs=self.epochs, batch_size=self.batch_size)



    def evaluate(self, samples):
        
        """
        Evaluates the model's performance on a set of samples.

        This method is used to assess the accuracy of the model in predicting the correct
        transition and dependency types. The expected accuracy range is between 75% and 85%.

        Parameters:
            samples (list[Sample]): A list of samples to evaluate the model's performance.
        """
        X, y = self.prepare_data(samples)
        results = self.model.evaluate(X, y, verbose=0)
        print("Evaluation results - Loss: {:.4f}, Accuracy: {:.4f}".format(results[0], results[3]))
        return results
    
    
    def run(self, sents: list[list['Token']]):
        """
        Executes the trained dependency parser on a list of sentences to predict dependency arcs.

        For each sentence:
            - Initializes a parser state.
            - Repeatedly predicts the next transition and relation using the model.
            - Applies the transition to update the parser state.
            - Continues until all sentences are fully parsed (i.e., final states reached).

        Args:
            sents (list[list[Token]]): A list of sentences, where each sentence is a list of Token objects.

        Returns:
            list[set[tuple]]: A list of sets, where each set contains the predicted dependency arcs 
                            for one sentence, in the form (head_id, relation_label, dependent_id).
        """
        
        arc_eager = ArcEager()

        final_arcs = [None] * len(sents)  # Lista que almacenará los arcos predichos de cada oración
        
        # Inicializamos un estado de parser state por cada oración
        active_states = {i: arc_eager.create_initial_state(sent) for i, sent in enumerate(sents)}

        while active_states:  # Mientras haya oraciones pendientes de parsear
            samples_list = []
            for idx, state in active_states.items():
                # Se crea un objeto Sample con transición "DUMMY" para extraer features del estado actual.
                # Aunque la transición no es real, Sample la necesita para funcionar, y prepare_data también. 
                # NO se usa en el modelo
                samples_list.append(Sample(state, Transition("DUMMY")))

            # Convertimos los estados actuales en vectores de entrada para la red
            X, _ = self.prepare_data(samples_list)

            # La red predice las probabilidades de transición y de etiqueta de dependencia
            trans_probs, rel_probs = self.model.predict(X)

            new_active_states = {}  # Estados que seguirán activos en la siguiente iteración

            for (idx, state), t_prob, r_prob in zip(active_states.items(), trans_probs, rel_probs):
                # Tomamos la acción y etiqueta con mayor probabilidad para cada oración
                trans_idx = int(np.argmax(t_prob))
                rel_idx = int(np.argmax(r_prob))
                action = list(self.transition_vocab.keys())[trans_idx]

                # Solo si la acción es LEFT-ARC o RIGHT-ARC, se predice una etiqueta de dependencia
                if action in ["LEFT-ARC", "RIGHT-ARC"]:
                    relation = list(self.deprel_vocab.keys())[rel_idx]
                else:
                    relation = None  # SHIFT y REDUCE no generan arcos, por tanto no necesitan etiqueta

                pred_transition = Transition(action, relation)

                # Si la acción predicha no es válida en el estado actual, forzamos un SHIFT
                if action == "LEFT-ARC" and not arc_eager.LA_is_valid(state):
                    pred_transition = Transition("SHIFT")
                elif action == "RIGHT-ARC" and not arc_eager.RA_is_valid(state):
                    pred_transition = Transition("SHIFT")
                elif action == "REDUCE" and not arc_eager.REDUCE_is_valid(state):
                    pred_transition = Transition("SHIFT")

                # Aplicamos la transición al estado
                arc_eager.apply_transition(state, pred_transition)

                # Si se ha terminado de parsear la oración, almacenamos los arcos resultantes
                if arc_eager.final_state(state):
                    final_arcs[idx] = state.A
                else:
                    # Si no, la oración sigue activa
                    new_active_states[idx] = state

            # Actualizamos los estados activos para la siguiente iteración
            active_states = new_active_states

        return final_arcs  # Lista de conjuntos de arcos predichos por oración

