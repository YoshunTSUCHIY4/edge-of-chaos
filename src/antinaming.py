"""命名回避: 名前が付きそうになったら、その名前の方向を条件から引く。"""
import torch

LABELS = """face person man woman child baby crowd hand eye mouth skull skeleton statue mask
dog cat horse cow sheep pig goat deer bear lion tiger elephant giraffe zebra monkey rabbit mouse
fox wolf bird owl eagle duck chicken peacock fish shark whale dolphin octopus jellyfish crab
turtle snake lizard frog dinosaur dragon butterfly bee spider ant insect snail shell coral
tree forest leaf flower rose sunflower mushroom grass cactus fruit apple orange banana grape
strawberry tomato vegetable bread cake pizza egg meat cup bottle plate bowl
mountain hill ocean beach wave river lake waterfall desert island cave rock crystal snow ice
glacier volcano fire smoke cloud sky sunset rainbow lightning moon sun star galaxy planet
house building tower castle church temple bridge road street city window door stairs wall fence
room chair table bed lamp clock mirror book newspaper painting map flag
car truck bus train bicycle motorcycle boat ship airplane rocket robot machine computer phone
keyboard camera television guitar piano violin drum ball toy umbrella hat shoe dress shirt
fabric carpet curtain rope feather fur knife sword coin jewelry key""".split()


class AntiNaming:
    def __init__(self, c, vision, encode_text, labels=None):
        if not 0 <= c["tau"] <= 1 or c["score"] not in ("sigmoid", "softmax"):
            raise ValueError("antinaming.tau または score が不正です")
        self.c, self.encode_text = c, encode_text
        self.labels = list(labels or LABELS)
        self.text = vision.embed_texts([c["prompt_template"].format(x) for x in self.labels])
        self.scale, self.bias = vision.logit_params()
        self.cache = {}

    def classify(self, e_vis):
        """(最大確率, ラベル)。命名回避がオフでも指標として使う。"""
        logits = self.text @ e_vis * self.scale + self.bias
        p = torch.sigmoid(logits) if self.c["score"] == "sigmoid" else torch.softmax(logits, 0)
        i = int(p.argmax())
        return float(p[i]), self.labels[i]

    def direction(self, label):
        """描画側テキストエンコーダでのラベル埋め込み。トークンごとに単位長。"""
        if label not in self.cache:
            d = self.encode_text(label).cpu()
            if self.c["center"]:
                d = d - self.encode_text("").cpu()
            self.cache[label] = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.cache[label]

    def apply(self, cond, prob, label, base):
        """(条件, 発動したか)。λ は基底トークンのノルムを単位とする。"""
        if not self.c["enabled"] or prob <= self.c["tau"]:
            return cond, False
        d = self.direction(label).clone()
        d[:, 0] = 0  # 先頭の開始トークンはどの文でも同じなので触らない
        return cond - self.c["lam"] * d * base.norm(dim=-1, keepdim=True), True
