class Value:
    """Stores a single scalar value."""

    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data ** other, (self,), f'**{other}')
        return out

    def __rmul__(self, other):
        return self * other

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other**-1


from graphviz import Digraph

def trace(root):
    nodes, edges = set(), set()
    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    build(root)
    return nodes, edges

def draw_dot(root):
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'})
    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n))
        dot.node(name=uid, label=f"{{ {n.label} | data {n.data:.4f} | grad {n.grad:.4f} }}", shape='record')
        if n._op:
            dot.node(name=uid + n._op, label=n._op)
            dot.edge(uid + n._op, uid)
    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)
    return dot


# --- Demo ---
a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')
e = a * b; e.label = 'e'
d = e + c; d.label = 'd'
f = Value(-2.0, label='f')
L = d * f; L.label = 'L'

print(L)
print(f"a={a.data}, b={b.data}, c={c.data}, e={e.data}, d={d.data}, f={f.data}, L={L.data}")

# --- Manual backpropagation ---
# dL/dL = 1
L.grad = 1.0
# L = d * f  =>  dL/dd = f,  dL/df = d
f.grad = d.data       # dL/df = d
d.grad = f.data       # dL/dd = f
# d = e + c  =>  dL/de = dL/dd * 1,  dL/dc = dL/dd * 1
e.grad = d.grad
c.grad = d.grad
# e = a * b  =>  dL/da = dL/de * b,  dL/db = dL/de * a
a.grad = b.data * e.grad
b.grad = a.data * e.grad

print(f"\nManual gradients:")
print(f"  a.grad={a.grad}, b.grad={b.grad}, c.grad={c.grad}")
print(f"  e.grad={e.grad}, d.grad={d.grad}, f.grad={f.grad}")

dot = draw_dot(L)
print("\nGraph rendered — call dot.render('graph') to save SVG.")
