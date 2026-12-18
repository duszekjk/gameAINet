"""Compare actual Swift and C# mosaic optimizers without native UI frameworks."""
import pathlib, subprocess, tempfile, random
root = pathlib.Path(__file__).resolve().parents[1]
swift = (root / "Sources/GameAINet/WorkspaceDesign.swift").read_text()
cs = (root / "windows/native/WorkspaceMosaic.cs").read_text()
def section(s, a, b):
    return s[s.index(a):s.index(b,s.index(a))]
swift_core = section(swift,"private struct MosaicCell","private final class MosaicOptimizer") + section(swift,"private enum MosaicPacking","private struct WorkspaceMosaicLayout")
cs_core = section(cs,"    private record Cell","    private readonly Dictionary<string, Plan>") + section(cs,"    private static Plan Pack","    private Plan GetPlan")
rng = random.Random(42)
cases = [(w,h,[(i*2,*rng.choice([(1,1),(2,1),(4,2),(8,1),(8,4)])) for i in range(n)]) for w in (320,768,1152,1920,2560) for h in (640,1080) for n in (1,8,24)]
with tempfile.TemporaryDirectory() as tmp:
    p=pathlib.Path(tmp)
    swift_lines=["import Foundation",swift_core]
    cs_lines=["using System; using System.Collections.Generic; using System.Linq;", "class Program {",cs_core,"static void Main() {"]
    for w,h,cells in cases:
        sc=",".join(f"MosaicCell(index:{i},columns:{c},rows:{r})" for i,c,r in cells)
        cc=",".join(f"new Cell({i},{c},{r})" for i,c,r in cells)
        swift_lines.append('do { let p = MosaicPacking.optimize(MosaicRequest(cells:['+sc+f'],width:{w},height:{h})); '+r'print(String(p.columns)+":"+p.placements.sorted{$0.index<$1.index}.map{"\($0.index),\($0.column),\($0.row),\($0.width),\($0.height)"}.joined(separator:";")) }')
        cs_lines.append('{ var p=Optimize(new Cell[]{'+cc+f'}},{w},{h},default); '+ 'Console.WriteLine(p.Columns+":"+string.Join(";",p.Items.OrderBy(x=>x.Index).Select(x=>$"{x.Index},{x.X},{x.Y},{x.W},{x.H}"))); }')
    (p/"main.swift").write_text("\n".join(swift_lines))
    subprocess.run(["swiftc","-O",str(p/"main.swift"),"-o",str(p/"swift-test")],check=True)
    subprocess.run(["dotnet","new","console","--output",str(p/"cs"),"--no-restore"],check=True,stdout=subprocess.DEVNULL)
    (p/"cs/Program.cs").write_text("\n".join(cs_lines+["}}"]))
    subprocess.run(["dotnet","build",str(p/"cs"),"-c","Release","-o",str(p/"out")],check=True,stdout=subprocess.DEVNULL)
    a=subprocess.check_output([str(p/"swift-test")],text=True).splitlines()
    b=subprocess.check_output(["dotnet",str(p/"out/cs.dll")],text=True).splitlines()
    assert len(a)==len(b)==len(cases)
    for case,x,y in zip(cases,a,b):
        assert x==y,(case,x,y)
    print(f"Matched {len(cases)} layout cases.")
