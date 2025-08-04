

from model import GPT2PPL
import time
# initialize the model
model = GPT2PPL()

sentence = "Christianity is a monotheistic religion based on the life and teachings of Jesus Christ, believed to be the Son of God and the Messiah. It is the world's largest religion, with over two billion followers."
s=time.time()
model(sentence)
e=time.time()
print("time",e-s)