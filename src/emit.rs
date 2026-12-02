//! Writes a `Program` as IEC 61131-3 Structured Text (two dialects) and as C99.

use crate::cli::Dialect;
use crate::program::{real, Program, Stmt, Task, Var};

/// Replaces anything that could close or confuse a comment.
pub fn comment_safe(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .replace("(*", "( *")
        .replace("*)", "* )")
        .replace("/*", "/ *")
        .replace("*/", "* /")
}

fn indent(level: usize) -> String {
    "    ".repeat(level)
}

// ------------------------------------------------------------------ Structured Text

struct St<'a> {
    program: &'a Program,
    scl: bool,
}

impl St<'_> {
    /// A variable as it is written in the body.
    fn name(&self, ident: &str) -> String {
        if self.scl {
            format!("#{ident}")
        } else {
            ident.to_string()
        }
    }

    fn var(&self, v: Var) -> String {
        let ident = match v {
            Var::Out => self.program.out_name.clone(),
            Var::Class(c) => format!("S{c}"),
            Var::Leaf => "Leaf".to_string(),
            Var::Hidden => "H".to_string(),
        };
        self.name(&ident)
    }

    fn input(&self, i: usize) -> String {
        self.name(&self.program.inputs[i].ident)
    }

    fn statements(&self, stmts: &[Stmt], level: usize, out: &mut String) {
        let pad = indent(level);
        for s in stmts {
            match s {
                Stmt::Set(v, value) => {
                    out.push_str(&format!("{pad}{} := {};\n", self.var(*v), real(*value)));
                }
                Stmt::AddTerms(v, list) => {
                    let name = self.var(*v);
                    let mut line = format!("{pad}{name} := {name}");
                    for (w, i) in list {
                        let sign = if *w < 0.0 { '-' } else { '+' };
                        line.push_str(&format!(" {sign} {} * {}", real(w.abs()), self.input(*i)));
                    }
                    out.push_str(&line);
                    out.push_str(";\n");
                }
                Stmt::AddScaled(v, factor, other) => {
                    let name = self.var(*v);
                    out.push_str(&format!(
                        "{pad}{name} := {name} + {} * {};\n",
                        real(*factor),
                        self.var(*other)
                    ));
                }
                Stmt::AddTanh(v, weight) => {
                    let (h, e, name) = (self.var(Var::Hidden), self.name("E"), self.var(*v));
                    // tanh(h) = (e^2h - 1) / (e^2h + 1); the clamp keeps EXP in range
                    // and does not change the result, which is 1.0 in REAL beyond 10.
                    out.push_str(&format!("{pad}IF {h} > 10.0 THEN\n{pad}    {h} := 10.0;\n{pad}ELSIF {h} < -10.0 THEN\n{pad}    {h} := -10.0;\n{pad}END_IF;\n"));
                    out.push_str(&format!("{pad}{e} := EXP(2.0 * {h});\n"));
                    let (w, sign) = (real(weight.abs()), if *weight < 0.0 { '-' } else { '+' });
                    out.push_str(&format!(
                        "{pad}{name} := {name} {sign} {w} * (({e} - 1.0) / ({e} + 1.0));\n"
                    ));
                }
                Stmt::Split {
                    feature,
                    threshold,
                    yes,
                    no,
                } => {
                    out.push_str(&format!(
                        "{pad}IF {} <= {} THEN\n",
                        self.input(*feature),
                        real(*threshold)
                    ));
                    self.statements(yes, level + 1, out);
                    out.push_str(&format!("{pad}ELSE\n"));
                    self.statements(no, level + 1, out);
                    out.push_str(&format!("{pad}END_IF;\n"));
                }
            }
        }
    }
}

/// The Structured Text source of the block. `header` is a comment text without
/// comment marks.
pub fn structured_text(p: &Program, dialect: Dialect, header: &str) -> String {
    let w = St {
        program: p,
        scl: dialect == Dialect::Scl,
    };
    let (real_t, bool_t, int_t) = if w.scl {
        ("Real", "Bool", "Int")
    } else {
        ("REAL", "BOOL", "INT")
    };
    let mut o = String::new();
    o.push_str("(*\n");
    for line in header.lines() {
        o.push_str(&format!("   {}\n", comment_safe(line)));
    }
    o.push_str("*)\n");
    if w.scl {
        o.push_str(&format!(
            "FUNCTION_BLOCK \"{}\"\n{{ S7_Optimized_Access := 'TRUE' }}\nVERSION : 0.1\n",
            p.name
        ));
    } else {
        o.push_str(&format!("FUNCTION_BLOCK {}\n", p.name));
    }
    o.push_str("VAR_INPUT\n");
    for i in &p.inputs {
        o.push_str(&format!(
            "    {} : {real_t};    (* trained from {} to {} *)\n",
            i.ident,
            real(i.min),
            real(i.max)
        ));
    }
    o.push_str("END_VAR\nVAR_OUTPUT\n");
    match &p.task {
        Task::Regression => o.push_str(&format!("    {} : {real_t};\n", p.out_name)),
        Task::Classes(_) => o.push_str(&format!("    Class : {int_t};\n    Score : {real_t};\n")),
    }
    o.push_str(&format!("    InRange : {bool_t};\nEND_VAR\n"));
    let mut locals: Vec<String> = Vec::new();
    if p.uses_leaf {
        locals.push("Leaf".into());
    }
    if p.uses_tanh {
        locals.push("H".into());
        locals.push("E".into());
    }
    let classes = p.classes();
    if classes > 2 {
        locals.extend((0..classes).map(|c| format!("S{c}")));
        locals.push("Best".into());
    }
    if !locals.is_empty() {
        o.push_str(if w.scl { "VAR_TEMP\n" } else { "VAR\n" });
        for l in &locals {
            o.push_str(&format!("    {l} : {real_t};\n"));
        }
        o.push_str("END_VAR\n");
    }
    if w.scl {
        o.push_str("BEGIN\n");
    }
    // Range flag: FALSE when any input is outside what the model was trained on.
    let checks: Vec<String> = (0..p.inputs.len())
        .map(|i| {
            let x = w.input(i);
            format!(
                "({x} >= {}) AND ({x} <= {})",
                real(p.inputs[i].min),
                real(p.inputs[i].max)
            )
        })
        .collect();
    o.push_str(&format!(
        "{} := {};\n",
        w.name("InRange"),
        checks.join("\n    AND ")
    ));
    w.statements(&p.body, 0, &mut o);
    match &p.task {
        Task::Regression => {}
        Task::Classes(labels) if labels.len() == 2 => {
            let class = w.name("Class");
            o.push_str(&format!(
                "IF {} >= 0.0 THEN\n    {class} := 1;\nELSE\n    {class} := 0;\nEND_IF;\n",
                w.var(Var::Out)
            ));
        }
        Task::Classes(labels) => {
            let (best, class, score) = (w.name("Best"), w.name("Class"), w.name("Score"));
            o.push_str(&format!(
                "{best} := {};\n{class} := 0;\n",
                w.var(Var::Class(0))
            ));
            for c in 1..labels.len() {
                let s = w.var(Var::Class(c));
                o.push_str(&format!(
                    "IF {s} > {best} THEN\n    {best} := {s};\n    {class} := {c};\nEND_IF;\n"
                ));
            }
            o.push_str(&format!("{score} := {best};\n"));
        }
    }
    o.push_str("END_FUNCTION_BLOCK\n");
    o
}

// ------------------------------------------------------------------ C99

struct C;

impl C {
    fn var(&self, v: Var) -> String {
        match v {
            Var::Out => "out".to_string(),
            Var::Class(c) => format!("s{c}"),
            Var::Leaf => "leaf".to_string(),
            Var::Hidden => "hidden".to_string(),
        }
    }

    fn statements(&self, stmts: &[Stmt], level: usize, o: &mut String) {
        let pad = indent(level);
        for s in stmts {
            match s {
                Stmt::Set(v, value) => {
                    o.push_str(&format!("{pad}{} = {}f;\n", self.var(*v), real(*value)))
                }
                Stmt::AddTerms(v, list) => {
                    let name = self.var(*v);
                    let mut line = format!("{pad}{name} = {name}");
                    for (w, i) in list {
                        let sign = if *w < 0.0 { '-' } else { '+' };
                        line.push_str(&format!(" {sign} {}f * x[{i}]", real(w.abs())));
                    }
                    o.push_str(&line);
                    o.push_str(";\n");
                }
                Stmt::AddScaled(v, f, other) => {
                    let name = self.var(*v);
                    o.push_str(&format!(
                        "{pad}{name} = {name} + {}f * {};\n",
                        real(*f),
                        self.var(*other)
                    ));
                }
                Stmt::AddTanh(v, weight) => {
                    let name = self.var(*v);
                    let sign = if *weight < 0.0 { '-' } else { '+' };
                    o.push_str(&format!(
                        "{pad}{name} = {name} {sign} {}f * tanhf(hidden);\n",
                        real(weight.abs())
                    ));
                }
                Stmt::Split {
                    feature,
                    threshold,
                    yes,
                    no,
                } => {
                    o.push_str(&format!(
                        "{pad}if (x[{feature}] <= {}f) {{\n",
                        real(*threshold)
                    ));
                    self.statements(yes, level + 1, o);
                    o.push_str(&format!("{pad}}} else {{\n"));
                    self.statements(no, level + 1, o);
                    o.push_str(&format!("{pad}}}\n"));
                }
            }
        }
    }
}

/// The `.h` and `.c` text. `header` is a comment text without comment marks.
pub fn c_files(p: &Program, header: &str) -> (String, String) {
    let guard = format!("{}_H", p.name.to_uppercase());
    let count = p.inputs.len();
    let comment: String = header
        .lines()
        .map(|l| format!("   {}\n", comment_safe(l)))
        .collect();
    let signature = match &p.task {
        Task::Regression => format!("void {}_predict(const float x[{count}], float *result, int *in_range)", p.name),
        Task::Classes(_) => format!(
            "void {}_predict(const float x[{count}], int *class_index, float *score, int *in_range)",
            p.name
        ),
    };
    let mut h = format!(
        "/*\n{comment}*/\n#ifndef {guard}\n#define {guard}\n\n#define {}_INPUTS {count}\n\n",
        p.name.to_uppercase()
    );
    h.push_str("/* Inputs, in the order x[0] .. x[N-1]:\n");
    for (i, input) in p.inputs.iter().enumerate() {
        h.push_str(&format!(
            "   x[{i}] {}  trained from {} to {}\n",
            input.ident,
            real(input.min),
            real(input.max)
        ));
    }
    h.push_str("*/\n");
    if let Task::Classes(labels) = &p.task {
        h.push_str("\n/* class_index, in order:");
        for (i, l) in labels.iter().enumerate() {
            h.push_str(&format!(" {i} = {};", comment_safe(l)));
        }
        h.push_str(" */\n");
    }
    h.push_str(&format!("\n/* in_range is 0 when any input is outside its trained range or is not a number. */\n{signature};\n\n#endif\n"));

    let w = C;
    let mut c = format!("/*\n{comment}*/\n#include \"{}.h\"\n", p.name);
    if p.uses_tanh {
        c.push_str("#include <math.h>\n");
    }
    c.push_str(&format!("\n{signature} {{\n"));
    match &p.task {
        Task::Regression => c.push_str("    float out = 0.0f;\n"),
        Task::Classes(l) if l.len() == 2 => c.push_str("    float out = 0.0f;\n"),
        Task::Classes(l) => {
            for k in 0..l.len() {
                c.push_str(&format!("    float s{k} = 0.0f;\n"));
            }
        }
    }
    if p.uses_leaf {
        c.push_str("    float leaf = 0.0f;\n");
    }
    if p.uses_tanh {
        c.push_str("    float hidden = 0.0f;\n");
    }
    let checks: Vec<String> = (0..count)
        .map(|i| {
            format!(
                "x[{i}] >= {}f && x[{i}] <= {}f",
                real(p.inputs[i].min),
                real(p.inputs[i].max)
            )
        })
        .collect();
    c.push_str(&format!(
        "    *in_range = ({}) ? 1 : 0;\n",
        checks.join("\n        && ")
    ));
    w.statements(&p.body, 1, &mut c);
    match &p.task {
        Task::Regression => c.push_str("    *result = out;\n"),
        Task::Classes(l) if l.len() == 2 => {
            c.push_str("    *score = out;\n    *class_index = out >= 0.0f ? 1 : 0;\n");
        }
        Task::Classes(l) => {
            c.push_str("    {\n        float best = s0;\n        int index = 0;\n");
            for k in 1..l.len() {
                c.push_str(&format!("        if (s{k} > best) {{\n            best = s{k};\n            index = {k};\n        }}\n"));
            }
            c.push_str("        *score = best;\n        *class_index = index;\n    }\n");
        }
    }
    c.push_str("}\n");
    (h, c)
}
