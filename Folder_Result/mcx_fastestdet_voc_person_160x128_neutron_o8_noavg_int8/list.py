# ===== Low-level TFLite op listing =====

from tensorflow.lite.python import schema_py_generated as schema_fb

def builtin_code_to_name(code):
    mapping = {
        v: k for k, v in schema_fb.BuiltinOperator.__dict__.items()
        if isinstance(v, int)
    }
    return mapping.get(code, f"UNKNOWN_{code}")

def list_tflite_ops(tflite_path):
    buf = open(tflite_path, "rb").read()
    model = schema_fb.Model.GetRootAsModel(buf, 0)

    print("Subgraphs:", model.SubgraphsLength())
    print("OperatorCodes:", model.OperatorCodesLength())

    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        print(f"\nSubgraph {sg_idx}: {sg.Name().decode() if sg.Name() else ''}")
        print("Operators:", sg.OperatorsLength())

        for op_idx in range(sg.OperatorsLength()):
            op = sg.Operators(op_idx)
            opcode = model.OperatorCodes(op.OpcodeIndex())

            builtin_code = opcode.BuiltinCode()
            name = builtin_code_to_name(builtin_code)

            if name == "CUSTOM":
                custom = opcode.CustomCode()
                if custom:
                    name = "CUSTOM:" + custom.decode("utf-8", errors="ignore")

            inputs = [op.Inputs(i) for i in range(op.InputsLength())]
            outputs = [op.Outputs(i) for i in range(op.OutputsLength())]

            print(f"{op_idx:03d}: {name:30s} inputs={inputs} outputs={outputs}")

list_tflite_ops("mcx_fastestdet_person_160x128_neutronfriendly_int8_npu.tflite")