"""Trusted geometry builder shared by the first- and second-order ply mesh exporters."""


def geo_for_stack(
    length, width, levels, *, order=1, size_min=0.12, size_max=0.16, edge_segments=None
):
    eps = 1e-5
    lines = ['SetFactory("OpenCASCADE");']
    for i, (lo, hi) in enumerate(zip(levels, levels[1:]), 1):
        lines.append(f"Box({i}) = {{0,0,{lo}, {length},{width},{hi - lo}}};")
    lines.append("Coherence;")
    for i, (lo, hi) in enumerate(zip(levels, levels[1:]), 1):
        bounds = [-eps, -eps, lo - eps, length + eps, width + eps, hi + eps]

        def box(key, kind, values):
            lines.append(f"{key}() = {kind} In BoundingBox {{{','.join(map(str, values))}}};")

        box("ply", "Volume", bounds)
        lines.append(f'Physical Volume("ply_{i - 1}",{i}) = {{ply()}};')
        for axis, dim in enumerate((length, width)):
            low, high = bounds.copy(), bounds.copy()
            low[axis + 3] = eps
            high[axis] = dim - eps
            box("master", "Surface", low)
            box("slave", "Surface", high)
            shift = [0, 0, 0]
            shift[axis] = dim
            lines.append(
                f"Periodic Surface {{slave()}} = {{master()}} Translate {{{','.join(map(str, shift))}}};"
            )
    if edge_segments is not None:
        for z in levels:
            for axis in (0, 1):
                for fixed in (0, (width, length)[axis]):
                    lower, upper = [-eps, -eps, z - eps], [length + eps, width + eps, z + eps]
                    lower[1 - axis], upper[1 - axis] = fixed - eps, fixed + eps
                    bounds = ",".join(str(x) for x in lower + upper)
                    lines.append(f"edges() = Curve In BoundingBox {{{bounds}}};")
                    lines.append(f"Transfinite Curve {{edges()}} = {edge_segments + 1};")
    if order == 2:
        lines += [
            "Mesh.RecombineAll = 0;",
            "Mesh.Recombine3DAll = 0;",
            "Mesh.SecondOrderIncomplete = 0;",
            "Mesh.HighOrderOptimize = 0;",
        ]
    lines += [
        "Mesh.Algorithm = 6;",
        "Mesh.Algorithm3D = 1;",
        f"Mesh.MeshSizeMin = {size_min};",
        f"Mesh.MeshSizeMax = {size_max};",
        f"Mesh.ElementOrder = {order};",
        "Mesh.RandomSeed = 3;",
        "Mesh.MshFileVersion = 4.1;",
    ]
    return "\n".join(lines) + "\n"
