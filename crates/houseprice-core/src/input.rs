//! Headered or positional CSV, or a JSON array of named transaction objects.
use super::*;
use std::io::{BufRead, BufReader, Read};

#[derive(Default, Debug)]
pub struct Panel {
    pub sales: Vec<Sale>,
    pub homes: Vec<Home>,
    pub dropped: usize,
}

fn missing(s: &str) -> bool {
    ["", ".", "na", "n/a", "null", "nan"]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
}

impl Panel {
    fn push(&mut self, row: &csv::StringRecord, hed: bool, n: usize) -> Result<()> {
        if row.len() < 4 || (hed && row.len() < 6) {
            return Err("missing columns");
        }
        let fields = if hed { row.len() } else { 4 };
        if row.iter().take(fields).any(missing) {
            self.dropped += 1;
            return Ok(());
        }
        let sale = Sale {
            id: row[0].parse().map_err(|_| "invalid id")?,
            t: row[1].parse().map_err(|_| "invalid period")?,
            price: row[2].parse().map_err(|_| "invalid price")?,
            kind: match &row[3] {
                "P" => Kind::Purchase,
                "A" => Kind::Appraisal,
                _ => return Err("expected P or A"),
            },
        };
        if sale.t >= n || !positive(sale.price) {
            return Err(INVALID);
        }
        if hed {
            let number = |s: &str| {
                s.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or(INVALID)
            };
            let features = row.iter().skip(6).map(number).collect::<Result<Vec<_>>>()?;
            if self
                .homes
                .first()
                .is_some_and(|h| h.features.len() != features.len())
            {
                return Err("inconsistent feature count");
            }
            self.homes.push(Home {
                sale,
                xy: [number(&row[4])?, number(&row[5])?],
                features,
            });
        } else {
            self.sales.push(sale)
        }
        Ok(())
    }
}

/// Complete cases among the fields used by this estimator. Detect gzip by magic bytes.
pub fn read_panel(input: impl Read, n: usize, hed: bool) -> std::result::Result<Panel, String> {
    dimension(n)?;
    let mut source = BufReader::new(input);
    let err = |e: std::io::Error| e.to_string();
    let reader: Box<dyn Read + '_> = if source.fill_buf().map_err(err)?.starts_with(&[31, 139]) {
        Box::new(flate2::read::MultiGzDecoder::new(source))
    } else {
        Box::new(source)
    };
    let mut reader = BufReader::new(reader);
    let json = loop {
        let bytes = reader.fill_buf().map_err(err)?;
        if bytes.is_empty() {
            return Err("empty input".into());
        }
        if let Some(b) = bytes.iter().find(|b| !b.is_ascii_whitespace()) {
            break *b == b'[';
        }
        let len = bytes.len();
        reader.consume(len);
    };
    let mut panel = Panel::default();
    let mut row = csv::StringRecord::new();
    if json {
        use serde_json::Value;
        let values: Vec<Value> = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
        for (i, obj) in values.iter().enumerate() {
            if !obj.is_object() {
                return Err(format!("expected object at row {}", i + 1));
            }
            row.clear();
            let mut append = |v: &Value| match v {
                Value::Null => row.push_field(""),
                Value::String(s) => row.push_field(s.trim()),
                _ => row.push_field(&v.to_string()),
            };
            for key in ["id", "period", "price", "kind", "x", "y"] {
                append(&obj[key])
            }
            if hed {
                if let Some(f) = obj.get("features") {
                    for v in f.as_array().ok_or("expected features array")? {
                        append(v)
                    }
                }
            }
            panel
                .push(&row, hed, n)
                .map_err(|e| format!("row {}: {e}", i + 1))?;
        }
    } else {
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(false)
            .trim(csv::Trim::All)
            .from_reader(reader);
        let mut first = true;
        while csv.read_record(&mut row).map_err(|e| e.to_string())? {
            if std::mem::take(&mut first) && row.get(0) == Some("id") {
                let names = ["id", "period", "price", "kind", "x", "y"];
                if !row
                    .iter()
                    .take(if hed { 6 } else { 4 })
                    .eq(names.into_iter().take(if hed { 6 } else { 4 }))
                {
                    return Err("unexpected header order".into());
                }
                continue;
            }
            let line = row.position().unwrap().line();
            panel
                .push(&row, hed, n)
                .map_err(|e| format!("line {line}: {e}"))?;
        }
    }
    Ok(panel)
}
