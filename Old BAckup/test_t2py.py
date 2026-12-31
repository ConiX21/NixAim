import t2py, time
t2 = t2py.Titan2()
assert t2.connect()
for _ in range(300):
    t2.sendgvc([1, 5000, 0])
    time.sleep(0.01)
t2.sendgvc([0, 0, 0])
t2.disconnect()