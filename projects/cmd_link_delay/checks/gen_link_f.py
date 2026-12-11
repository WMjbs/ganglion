"""Writes link_f.gn: host -> device frames that may arrive 1-3 ticks late (and so out of order).
Bool and enum targets take only constants, so every kind/seq combination gets its own rule."""
FR = [("data", "true"), ("data", "false"), ("ping", "true"), ("ping", "false")]


def is_(pre, k, s):
    return f"{pre}kind == {k} && " + (f"{pre}seq" if s == "true" else f"!{pre}seq")


def put_f(k, s, v):
    return f"f_kind = {k}, f_seq = {s}, f_val = {v}"


def put_s(k, s):
    return f"s_kind = {k}, s_seq = {s}, s_val = val, s_age = false"


NONE_F = "f_kind = none, f_seq = false, f_val = 0"
NONE_S = "s_kind = none, s_seq = false, s_val = 0, s_age = false"
out = ["""// 호스트 -> 장치 프레임 (gen_link_f.py가 쓴다).  보낸 프레임은 1~3틱 뒤에 도착하거나 사라진다.
// 늦는 프레임은 "느린 칸" 하나에 머문다: 보낸 틱에 slow면 칸에 들어가고(칸이 비었을 때), 다음 틱에 slow면 또는
// 그다음 틱에는 반드시 풀려 도착한다(지연 2 또는 3).  풀리는 틱에 새로 보낸 프레임은 칸에 들어간다(늦어질 뿐 잃지 않는다).
// 그래서 늦은 프레임보다 뒤에 보낸 프레임이 먼저 도착할 수 있다.  복제는 없다.
// 손실: 링크가 살아 있으면 연속해서 잃거나 늦추는 프레임은 2개까지(늦는 프레임도 감시 시계에는 손실과 같다).
// 칸이 풀리는 틱에 밀려 들어간 프레임은 세지 않는다.  끊긴 틱에는 칸의 프레임도 사라진다.
ganglion link_f

input  kind : {none, data, ping}
input  seq  : bool
input  val  : int[0..3]
input  down : bool
input  drop : bool
input  slow : bool
state  f_kind : {none, data, ping} = none
state  f_seq  : bool = false
state  f_val  : int[0..3] = 0
state  loss   : int[0..2] = 0
state  s_kind : {none, data, ping} = none
state  s_seq  : bool = false
state  s_val  : int[0..3] = 0
state  s_age  : bool = false
""",
       f"rule down -> {NONE_F}, {NONE_S}, loss = 0",
       "// 칸이 풀린다: 칸의 프레임이 도착하고, 새 프레임은 칸에 들어간다"]
for sk, ss in FR:
    out.append(f"rule {is_('s_', sk, ss)} && (slow || s_age) && kind == none -> {put_f(sk, ss, 's_val')}, {NONE_S}, loss = 0")
    for nk, ns in FR:
        out.append(f"rule {is_('s_', sk, ss)} && (slow || s_age) && {is_('', nk, ns)} -> {put_f(sk, ss, 's_val')}, {put_s(nk, ns)}, loss = 0")
out.append("// 칸이 차 있고 풀리지 않는다: 새 프레임은 바로 간다")
out.append(f"rule s_kind != none && kind == none -> {NONE_F}, s_age = true")
out.append(f"rule s_kind != none && drop && loss < 2 -> {NONE_F}, s_age = true, loss = loss + 1")
for nk, ns in FR:
    out.append(f"rule s_kind != none && {is_('', nk, ns)} -> {put_f(nk, ns, 'val')}, s_age = true, loss = 0")
out.append("// 칸이 비어 있다")
out.append(f"rule kind == none -> {NONE_F}")
out.append(f"rule drop && loss < 2 -> {NONE_F}, loss = loss + 1")
for nk, ns in FR:
    out.append(f"rule slow && loss < 2 && {is_('', nk, ns)} -> {NONE_F}, {put_s(nk, ns)}, loss = loss + 1")
for nk, ns in FR[:-1]:
    out.append(f"rule {is_('', nk, ns)} -> {put_f(nk, ns, 'val')}, loss = 0")
out.append(f"else -> {put_f('ping', 'false', 'val')}, loss = 0")
import os
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "link_f.gn"), "w", encoding="utf-8").write("\n".join(out) + "\n")
