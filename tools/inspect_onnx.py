import sys
import onnx

path = sys.argv[1]
m = onnx.load(path)

print("模型:", path)
print("opset:", [(op.domain, op.version) for op in m.opset_import])
print("输入:")
for i in m.graph.input:
    dims = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in i.type.tensor_type.shape.dim]
    print("   ", i.name, dims, onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type))
print("输出:")
for o in m.graph.output:
    dims = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in o.type.tensor_type.shape.dim]
    print("   ", o.name, dims)
print("算子统计:")
from collections import Counter
c = Counter(n.op_type for n in m.graph.node)
print("   ", dict(c))
