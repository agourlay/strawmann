//! Prost's generated map fields use randomized HashMaps. Sort only map
//! entries, keeping all other repeated fields (especially operations,
//! points and nested payload lists) in their original wire order.
use prost::{
    Message,
    encoding::{decode_key, decode_varint, skip_field},
};

#[derive(Clone, Copy)]
pub(super) enum Shape {
    Upsert,
    Batch,
    Operation,
    Points,
    Point,
    Payload,
    Entry,
    Value,
    Struct,
    List,
    Vectors,
    Named,
}

impl Shape {
    pub fn encode(self, msg: impl Message) -> Vec<u8> {
        let mut bytes = msg.encode_to_vec();
        self.sort(&mut bytes);
        bytes
    }

    fn sort(self, bytes: &mut [u8]) {
        use Shape::{
            Batch, Entry, List, Named, Operation, Payload, Point, Points, Struct, Upsert, Value,
            Vectors,
        };
        let mut pos = 0;
        let mut entries = Vec::new();
        while pos < bytes.len() {
            let mut tail = &bytes[pos..];
            let (tag, wire) = decode_key(&mut tail).unwrap();
            skip_field(wire, tag, &mut tail, Default::default()).unwrap();
            let end = bytes.len() - tail.len();
            let child = match (self, tag) {
                (Upsert, 3) | (Points, 1) => Some(Point),
                (Batch, 3) => Some(Operation),
                (Operation, 1) => Some(Points),
                (Point, 4) => Some(Vectors),
                (Vectors, 2) => Some(Named),
                (Point | Payload, 3) | (Struct, 1) => Some(Entry),
                (Entry, 2) | (List, 1) => Some(Value),
                (Value, 6) => Some(Struct),
                (Value, 7) => Some(List),
                _ => None,
            };
            if let Some(shape) = child {
                let mut field = &bytes[pos..end];
                decode_key(&mut field).unwrap();
                let len = decode_varint(&mut field).unwrap() as usize;
                shape.sort(&mut bytes[end - len..end]);
            }
            if matches!((self, tag), (Point | Payload, 3) | (Struct | Named, 1)) {
                entries.push(pos..end);
            }
            pos = end;
        }
        if entries.len() > 1 {
            let start = entries[0].start;
            let end = entries.last().unwrap().end;
            entries.sort_by(|a, b| bytes[a.clone()].cmp(&bytes[b.clone()]));
            let sorted: Vec<_> = entries
                .iter()
                .flat_map(|r| bytes[r.clone()].iter().copied())
                .collect();
            bytes[start..end].copy_from_slice(&sorted);
        }
    }
}
