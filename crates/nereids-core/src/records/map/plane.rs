use super::*;
use serde::{Deserializer, Serializer};

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(untagged)]
enum Number {
    Value(f64),
    Special(Special),
    Missing,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Special {
    #[serde(rename = "Infinity")]
    Positive,
    #[serde(rename = "-Infinity")]
    Negative,
}

fn encode(x: f64) -> Number {
    match x {
        f64::INFINITY => Number::Special(Special::Positive),
        f64::NEG_INFINITY => Number::Special(Special::Negative),
        y if y.is_nan() => Number::Missing,
        y => Number::Value(y),
    }
}

fn decode(n: Number) -> f64 {
    match n {
        Number::Special(Special::Positive) => f64::INFINITY,
        Number::Special(Special::Negative) => f64::NEG_INFINITY,
        Number::Missing => f64::NAN,
        Number::Value(y) => y,
    }
}

pub(super) fn serialize<S: Serializer>(a: &Array2<f64>, s: S) -> Result<S::Ok, S::Error> {
    a.mapv(encode).serialize(s)
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Array2<f64>, D::Error> {
    Ok(Array2::<Number>::deserialize(d)?.mapv(decode))
}

pub(super) mod optional {
    use super::*;
    pub(in super::super) fn serialize<S: Serializer>(
        a: &Option<Array2<f64>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        a.as_ref().map(|x| x.mapv(encode)).serialize(s)
    }

    pub(in super::super) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Array2<f64>>, D::Error> {
        Ok(Option::<Array2<Number>>::deserialize(d)?.map(|x| x.mapv(decode)))
    }
}
