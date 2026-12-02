//! A small interpreter for exactly the Structured Text that fit2st writes:
//! assignments, REAL arithmetic in 32 bits, comparisons, AND, EXP and
//! IF / ELSIF / ELSE. It reads the written text back, so a wrong number in the
//! file shows up here. Both dialects are accepted.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Val {
    R(f32),
    I(i64),
    B(bool),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Id(String),
    Num(String),
    Sym(&'static str),
}

const SYMBOLS: [&str; 13] = [
    ":=", "<=", ">=", "<>", "<", ">", "+", "-", "*", "/", "(", ")", ";",
];

fn tokenize(text: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '(' && chars.get(i + 1) == Some(&'*') {
            let end = (i + 2..chars.len().saturating_sub(1))
                .find(|&k| chars[k] == '*' && chars[k + 1] == ')')
                .ok_or("a comment is never closed")?;
            i = end + 2;
        } else if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '{' {
            while i < chars.len() && chars[i] != '}' {
                i += 1;
            }
            i += 1;
        } else if c == '"' {
            let end = (i + 1..chars.len())
                .find(|&k| chars[k] == '"')
                .ok_or("a quote is never closed")?;
            out.push(Tok::Id(chars[i + 1..end].iter().collect()));
            i = end + 1;
        } else if c == '#' || c.is_ascii_alphabetic() || c == '_' {
            let start = if c == '#' { i + 1 } else { i };
            let mut k = start;
            while k < chars.len() && (chars[k].is_ascii_alphanumeric() || chars[k] == '_') {
                k += 1;
            }
            out.push(Tok::Id(chars[start..k].iter().collect()));
            i = k;
        } else if c.is_ascii_digit() {
            let mut k = i;
            while k < chars.len() && (chars[k].is_ascii_digit() || chars[k] == '.') {
                k += 1;
            }
            if k < chars.len() && (chars[k] == 'E' || chars[k] == 'e') {
                k += 1;
                if k < chars.len() && (chars[k] == '+' || chars[k] == '-') {
                    k += 1;
                }
                while k < chars.len() && chars[k].is_ascii_digit() {
                    k += 1;
                }
            }
            out.push(Tok::Num(chars[i..k].iter().collect()));
            i = k;
        } else if c == ':' && chars.get(i + 1) != Some(&'=') {
            out.push(Tok::Sym(":"));
            i += 1;
        } else {
            let rest: String = chars[i..chars.len().min(i + 2)].iter().collect();
            let sym = SYMBOLS
                .iter()
                .find(|s| rest.starts_with(**s))
                .ok_or_else(|| format!("unexpected character '{c}'"))?;
            out.push(Tok::Sym(sym));
            i += sym.len();
        }
    }
    Ok(out)
}

#[derive(Debug)]
enum Ex {
    Real(f32),
    Int(i64),
    Bool(bool),
    Var(usize),
    Neg(Box<Ex>),
    Bin(&'static str, Box<Ex>, Box<Ex>),
    Exp(Box<Ex>),
}

#[derive(Debug)]
enum Stmt {
    Assign(usize, Ex),
    If(Vec<(Ex, Vec<Stmt>)>, Vec<Stmt>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ty {
    Real,
    Int,
    Bool,
}

struct Parser {
    toks: Vec<Tok>,
    at: usize,
    vars: HashMap<String, usize>,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }
    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Tok::Id(s)) if s.eq_ignore_ascii_case(kw))
    }
    fn is_sym(&self, sym: &str) -> bool {
        matches!(self.peek(), Some(Tok::Sym(s)) if *s == sym)
    }
    fn next(&mut self) -> Result<Tok, String> {
        let t = self
            .toks
            .get(self.at)
            .cloned()
            .ok_or("the text ends too early")?;
        self.at += 1;
        Ok(t)
    }
    fn kw(&mut self, kw: &str) -> Result<(), String> {
        if self.is_kw(kw) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected {kw}, found {:?}", self.peek()))
        }
    }
    fn sym(&mut self, sym: &str) -> Result<(), String> {
        if self.is_sym(sym) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected '{sym}', found {:?}", self.peek()))
        }
    }

    fn expression(&mut self) -> Result<Ex, String> {
        let mut left = self.comparison()?;
        while self.is_kw("AND") {
            self.at += 1;
            left = Ex::Bin("AND", Box::new(left), Box::new(self.comparison()?));
        }
        Ok(left)
    }
    fn comparison(&mut self) -> Result<Ex, String> {
        let left = self.sum()?;
        for op in ["<=", ">=", "<", ">"] {
            if self.is_sym(op) {
                self.at += 1;
                return Ok(Ex::Bin(op, Box::new(left), Box::new(self.sum()?)));
            }
        }
        Ok(left)
    }
    fn sum(&mut self) -> Result<Ex, String> {
        let mut left = self.product()?;
        loop {
            let op = if self.is_sym("+") {
                "+"
            } else if self.is_sym("-") {
                "-"
            } else {
                return Ok(left);
            };
            self.at += 1;
            left = Ex::Bin(op, Box::new(left), Box::new(self.product()?));
        }
    }
    fn product(&mut self) -> Result<Ex, String> {
        let mut left = self.unary()?;
        loop {
            let op = if self.is_sym("*") {
                "*"
            } else if self.is_sym("/") {
                "/"
            } else {
                return Ok(left);
            };
            self.at += 1;
            left = Ex::Bin(op, Box::new(left), Box::new(self.unary()?));
        }
    }
    fn unary(&mut self) -> Result<Ex, String> {
        if self.is_sym("-") {
            self.at += 1;
            return Ok(Ex::Neg(Box::new(self.unary()?)));
        }
        self.primary()
    }
    fn primary(&mut self) -> Result<Ex, String> {
        match self.next()? {
            Tok::Num(text) => {
                if text.contains(['.', 'E', 'e']) {
                    text.parse::<f32>()
                        .map(Ex::Real)
                        .map_err(|_| format!("bad number {text}"))
                } else {
                    text.parse::<i64>()
                        .map(Ex::Int)
                        .map_err(|_| format!("bad number {text}"))
                }
            }
            Tok::Sym("(") => {
                let e = self.expression()?;
                self.sym(")")?;
                Ok(e)
            }
            Tok::Id(name) if name.eq_ignore_ascii_case("TRUE") => Ok(Ex::Bool(true)),
            Tok::Id(name) if name.eq_ignore_ascii_case("FALSE") => Ok(Ex::Bool(false)),
            Tok::Id(name) if name.eq_ignore_ascii_case("EXP") => {
                self.sym("(")?;
                let e = self.expression()?;
                self.sym(")")?;
                Ok(Ex::Exp(Box::new(e)))
            }
            Tok::Id(name) => self
                .vars
                .get(&name)
                .map(|i| Ex::Var(*i))
                .ok_or(format!("{name} is not declared")),
            other => Err(format!("unexpected {other:?} in an expression")),
        }
    }

    fn statements(&mut self, until: &[&str]) -> Result<Vec<Stmt>, String> {
        let mut out = Vec::new();
        while !until.iter().any(|k| self.is_kw(k)) {
            if self.is_kw("IF") {
                self.at += 1;
                let mut arms = Vec::new();
                let cond = self.expression()?;
                self.kw("THEN")?;
                arms.push((cond, self.statements(&["ELSIF", "ELSE", "END_IF"])?));
                let mut otherwise = Vec::new();
                loop {
                    if self.is_kw("ELSIF") {
                        self.at += 1;
                        let cond = self.expression()?;
                        self.kw("THEN")?;
                        arms.push((cond, self.statements(&["ELSIF", "ELSE", "END_IF"])?));
                    } else if self.is_kw("ELSE") {
                        self.at += 1;
                        otherwise = self.statements(&["END_IF"])?;
                    } else {
                        break;
                    }
                }
                self.kw("END_IF")?;
                self.sym(";")?;
                out.push(Stmt::If(arms, otherwise));
            } else {
                let Tok::Id(name) = self.next()? else {
                    return Err("a statement must start with a name".to_string());
                };
                let target = *self
                    .vars
                    .get(&name)
                    .ok_or(format!("{name} is not declared"))?;
                self.sym(":=")?;
                let value = self.expression()?;
                self.sym(";")?;
                out.push(Stmt::Assign(target, value));
            }
        }
        Ok(out)
    }
}

/// A parsed function block, ready to run.
pub struct Block {
    pub name: String,
    types: Vec<Ty>,
    names: Vec<String>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    body: Vec<Stmt>,
}

/// The outputs of one run, in declaration order.
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs(pub Vec<(String, f64)>);

impl Outputs {
    #[cfg(test)]
    pub fn get(&self, name: &str) -> Option<f64> {
        self.0
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| *v)
    }
}

impl Block {
    pub fn parse(text: &str) -> Result<Block, String> {
        let mut p = Parser {
            toks: tokenize(text)?,
            at: 0,
            vars: HashMap::new(),
        };
        p.kw("FUNCTION_BLOCK")?;
        let Tok::Id(name) = p.next()? else {
            return Err("the block has no name".to_string());
        };
        if p.is_kw("VERSION") {
            p.at += 1;
            p.sym(":")?;
            p.next()?;
        }
        let (mut types, mut names, mut inputs, mut outputs) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        loop {
            let section = ["VAR_INPUT", "VAR_OUTPUT", "VAR", "VAR_TEMP"]
                .into_iter()
                .find(|k| p.is_kw(k));
            let Some(section) = section else { break };
            p.at += 1;
            while !p.is_kw("END_VAR") {
                let Tok::Id(var) = p.next()? else {
                    return Err("a declaration must start with a name".to_string());
                };
                p.sym(":")?;
                let Tok::Id(ty) = p.next()? else {
                    return Err("a declaration needs a type".to_string());
                };
                let ty = match ty.to_ascii_uppercase().as_str() {
                    "REAL" => Ty::Real,
                    "INT" => Ty::Int,
                    "BOOL" => Ty::Bool,
                    other => return Err(format!("the type {other} is not part of the subset")),
                };
                p.sym(";")?;
                let index = types.len();
                p.vars.insert(var.clone(), index);
                types.push(ty);
                names.push(var);
                match section {
                    "VAR_INPUT" => inputs.push(index),
                    "VAR_OUTPUT" => outputs.push(index),
                    _ => {}
                }
            }
            p.kw("END_VAR")?;
        }
        if p.is_kw("BEGIN") {
            p.at += 1;
        }
        let body = p.statements(&["END_FUNCTION_BLOCK"])?;
        p.kw("END_FUNCTION_BLOCK")?;
        if p.peek().is_some() {
            return Err("there is text after END_FUNCTION_BLOCK".to_string());
        }
        Ok(Block {
            name,
            types,
            names,
            inputs,
            outputs,
            body,
        })
    }

    pub fn input_count(&self) -> usize {
        self.inputs.len()
    }

    pub fn output_count(&self) -> usize {
        self.outputs.len()
    }

    pub fn run(&self, input: &[f32]) -> Result<Outputs, String> {
        if input.len() != self.inputs.len() {
            return Err(format!(
                "{} takes {} inputs, {} were given",
                self.name,
                self.inputs.len(),
                input.len()
            ));
        }
        let mut mem: Vec<Val> = self
            .types
            .iter()
            .map(|t| match t {
                Ty::Real => Val::R(0.0),
                Ty::Int => Val::I(0),
                Ty::Bool => Val::B(false),
            })
            .collect();
        for (slot, v) in self.inputs.iter().zip(input) {
            mem[*slot] = Val::R(*v);
        }
        self.exec(&self.body, &mut mem)?;
        Ok(Outputs(
            self.outputs
                .iter()
                .map(|i| {
                    let v = match mem[*i] {
                        Val::R(r) => f64::from(r),
                        Val::I(n) => n as f64,
                        Val::B(b) => f64::from(u8::from(b)),
                    };
                    (self.names[*i].clone(), v)
                })
                .collect(),
        ))
    }

    fn exec(&self, stmts: &[Stmt], mem: &mut Vec<Val>) -> Result<(), String> {
        for s in stmts {
            match s {
                Stmt::Assign(target, e) => {
                    let v = eval(e, mem)?;
                    mem[*target] = match (self.types[*target], v) {
                        (Ty::Real, Val::R(_)) | (Ty::Int, Val::I(_)) | (Ty::Bool, Val::B(_)) => v,
                        (Ty::Real, Val::I(n)) => Val::R(n as f32),
                        _ => {
                            return Err(format!(
                                "{} gets a value of the wrong type",
                                self.names[*target]
                            ))
                        }
                    };
                }
                Stmt::If(arms, otherwise) => {
                    let mut taken = false;
                    for (cond, body) in arms {
                        if matches!(eval(cond, mem)?, Val::B(true)) {
                            self.exec(body, mem)?;
                            taken = true;
                            break;
                        }
                    }
                    if !taken {
                        self.exec(otherwise, mem)?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn real_of(v: Val) -> Result<f32, String> {
    match v {
        Val::R(r) => Ok(r),
        Val::I(n) => Ok(n as f32),
        Val::B(_) => Err("a BOOL used as a number".to_string()),
    }
}

fn eval(e: &Ex, mem: &[Val]) -> Result<Val, String> {
    Ok(match e {
        Ex::Real(r) => Val::R(*r),
        Ex::Int(n) => Val::I(*n),
        Ex::Bool(b) => Val::B(*b),
        Ex::Var(i) => mem[*i],
        Ex::Neg(a) => Val::R(-real_of(eval(a, mem)?)?),
        Ex::Exp(a) => Val::R(real_of(eval(a, mem)?)?.exp()),
        Ex::Bin(op, a, b) => {
            let (l, r) = (eval(a, mem)?, eval(b, mem)?);
            if *op == "AND" {
                return match (l, r) {
                    (Val::B(x), Val::B(y)) => Ok(Val::B(x && y)),
                    _ => Err("AND needs two BOOL values".to_string()),
                };
            }
            let (x, y) = (real_of(l)?, real_of(r)?);
            match *op {
                "+" => Val::R(x + y),
                "-" => Val::R(x - y),
                "*" => Val::R(x * y),
                "/" => Val::R(x / y),
                "<=" => Val::B(x <= y),
                ">=" => Val::B(x >= y),
                "<" => Val::B(x < y),
                ">" => Val::B(x > y),
                other => return Err(format!("unknown operator {other}")),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_a_small_block_in_both_dialects() {
        let iec = "(* c *)\nFUNCTION_BLOCK B\nVAR_INPUT\n X : REAL;\nEND_VAR\nVAR_OUTPUT\n Y : REAL;\n InRange : BOOL;\nEND_VAR\nInRange := (X >= 0.0) AND (X <= 10.0);\nY := 1.5;\nY := Y + 2.0 * X - 0.5 * X;\nIF X <= 3.0 THEN\n Y := Y + 100.0;\nELSIF X > 8.0 THEN\n Y := EXP(0.0);\nEND_IF;\nEND_FUNCTION_BLOCK\n";
        let scl = iec
            .replace(
                "FUNCTION_BLOCK B",
                "FUNCTION_BLOCK \"B\"\n{ S7_Optimized_Access := 'TRUE' }\nVERSION : 0.1",
            )
            .replace("InRange := (X", "BEGIN\n#InRange := (#X")
            .replace("AND (X", "AND (#X")
            .replace("Y := 1.5", "#Y := 1.5")
            .replace(
                "Y := Y + 2.0 * X - 0.5 * X",
                "#Y := #Y + 2.0 * #X - 0.5 * #X",
            )
            .replace("IF X", "IF #X")
            .replace("Y := Y + 100.0", "#Y := #Y + 100.0")
            .replace("ELSIF X", "ELSIF #X")
            .replace("Y := EXP", "#Y := EXP");
        for text in [iec, scl.as_str()] {
            let b = Block::parse(text).expect("parse");
            assert_eq!(b.run(&[2.0]).unwrap().get("Y"), Some(104.5));
            assert_eq!(b.run(&[5.0]).unwrap().get("Y"), Some(9.0));
            assert_eq!(b.run(&[9.0]).unwrap().get("Y"), Some(1.0));
            assert_eq!(b.run(&[11.0]).unwrap().get("InRange"), Some(0.0));
        }
    }

    #[test]
    fn rejects_text_outside_the_subset() {
        assert!(
            Block::parse("FUNCTION_BLOCK B VAR_INPUT X : STRING; END_VAR END_FUNCTION_BLOCK")
                .is_err()
        );
        assert!(Block::parse(
            "FUNCTION_BLOCK B VAR_INPUT X : REAL; END_VAR Z := 1.0; END_FUNCTION_BLOCK"
        )
        .is_err());
        assert!(Block::parse("garbage").is_err());
    }
}
