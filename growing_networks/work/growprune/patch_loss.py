s = open('gp.py').read()
s = s.replace("""        e, g = grad_norm(net, x, y)
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, 0.5)
        if mastered(net, task):
            return net, step
        w = P["window"]""", """        loss = P.get("loss", "squared")
        e, gw, gb = net.error_and_slopes(x, y, loss=loss)
        g = float(np.sqrt((gw ** 2).sum() + (gb ** 2).sum()))
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, 0.5, loss=loss)
        if mastered(net, task):
            return net, step
        w = P["window"]""")
open('gp.py', 'w').write(s)
print("ok", 'loss = P.get' in s)
