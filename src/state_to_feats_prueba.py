class Token:
    def __init__(self, form, upos):
        self.form = form
        self.upos = upos

class State:
    def __init__(self, S, B):
        self.S = S
        self.B = B

class Sample:
    def __init__(self, state):
        self._state = state

    def state_to_feats(self, order=1, nbuffer_feats=2, nstack_feats=2):
        stack = self._state.S
        buffer = self._state.B

        # FIRST-ORDER FEATURES
        word_stack_feats = [stack[-i-1].form if i < len(stack) else "<PAD>" for i in range(nstack_feats)]
        word_buffer_feats = [buffer[i].form if i < len(buffer) else "<PAD>" for i in range(nbuffer_feats)]
        first_order_words = word_stack_feats + word_buffer_feats  # 4

        upos_stack_feats = [stack[-i-1].upos if i < len(stack) else "<PAD>" for i in range(nstack_feats)]
        upos_buffer_feats = [buffer[i].upos if i < len(buffer) else "<PAD>" for i in range(nbuffer_feats)]
        first_order_upos = upos_stack_feats + upos_buffer_feats  # 4

        features_words = first_order_words
        features_upos = first_order_upos

        if order >= 2:
            # SECOND-ORDER: 2 combos x3 replicas = 6
            second_order_words = []
            second_order_upos = []
            if len(stack) >= 2:
                second_order_words.append(stack[-2].form + "_" + stack[-1].form)
                second_order_upos.append(stack[-2].upos + "_" + stack[-1].upos)
            else:
                second_order_words.append("<PAD>")
                second_order_upos.append("<PAD>")
            if len(stack) >= 1 and len(buffer) >= 1:
                second_order_words.append(stack[-1].form + "_" + buffer[0].form)
                second_order_upos.append(stack[-1].upos + "_" + buffer[0].upos)
            else:
                second_order_words.append("<PAD>")
                second_order_upos.append("<PAD>")
            # Replicar x3
            second_order_words *= 3  # 6
            second_order_upos *= 3   # 6
            features_words += second_order_words
            features_upos += second_order_upos

        if order >= 3:
            # THIRD-ORDER: 2 combos x2 replicas = 4
            third_order_words = []
            third_order_upos = []
            if len(stack) >= 2 and len(buffer) >= 1:
                third_order_words.append(
                    stack[-2].form + "_" + stack[-1].form + "_" + buffer[0].form
                )
                third_order_upos.append(
                    stack[-2].upos + "_" + stack[-1].upos + "_" + buffer[0].upos
                )
            else:
                third_order_words.append("<PAD>")
                third_order_upos.append("<PAD>")
            if len(stack) >= 1 and len(buffer) >= 2:
                third_order_words.append(
                    stack[-1].form + "_" + buffer[0].form + "_" + buffer[1].form
                )
                third_order_upos.append(
                    stack[-1].upos + "_" + buffer[0].upos + "_" + buffer[1].upos
                )
            else:
                third_order_words.append("<PAD>")
                third_order_upos.append("<PAD>")
            # Replicar x2
            third_order_words *= 2  # 4
            third_order_upos *= 2   # 4
            features_words += third_order_words
            features_upos += third_order_upos

        return features_words + features_upos


t1 = Token("Los", "DET")
t2 = Token("anillos", "NOUN")
t3 = Token("de", "ADP")
t4 = Token("poder", "ADJ")

# Definimos un estado con stack y buffer
# Stack -> [t1, t2]
# Buffer -> [t3, t4]
state = State(
    S=[t1, t2],
    B=[t3, t4]
)

parser = Sample(state)

print("Orden 1")
features_o1 = parser.state_to_feats(order=1)
print("Número de features:", len(features_o1))
print("Features:", features_o1, "\n")

print("Orden 2")
features_o2 = parser.state_to_feats(order=2)
print("Número de features:", len(features_o2))
print("Features:", features_o2, "\n")

print("Orden 3")
features_o3 = parser.state_to_feats(order=3)
print("Número de features:", len(features_o3))
print("Features:", features_o3, "\n")
