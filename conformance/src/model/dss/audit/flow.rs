//! Account for complete DATA frames received by the client. A stream grant
//! cannot spend connection credit twice or unblock a different stream.
use super::{Coverage, Event, Reply};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::model::dss) struct Transfer {
    step: usize,
    sid: u32,
    len: usize,
}

pub(super) fn check(
    coverage: &mut Coverage,
    events: &[Event],
    transfers: &[Transfer],
    replies: &[Reply],
    initial: u8,
) -> Result<()> {
    ensure!(replies.len() == 2, "missing multiplexed reply");
    let mut frames = transfers.iter().peekable();
    let mut connection = usize::from(initial);
    let mut windows = [0usize; 2];
    let mut received = [0usize; 2];
    let mut winner = None;
    let mut released = [false; 2];

    for (step, event) in events.iter().enumerate() {
        match *event {
            Event::Credit(slot) => {
                *windows.get_mut(slot).context("invalid credit peer")? += 3;
                winner.get_or_insert(slot);
            }
            Event::ConnectionCredit {} => {
                let first = winner.context("connection grant before stream credit")?;
                ensure!(
                    connection == 0
                        && received[first] == usize::from(initial)
                        && received[1 - first] == 0,
                    "expected one stream to exhaust connection credit"
                );
                coverage.first_credit[first] += 1;
                connection += 65535;
            }
            Event::ResumeStream(slot) | Event::Cancel(slot) => {
                ensure!(
                    slot < 2 && !released[slot] && received[slot] == 3 && windows[slot] == 0,
                    "expected a parked three-byte prefix"
                );
                let sibling = 1 - slot;
                if !released[sibling] {
                    ensure!(
                        received[sibling] == 3,
                        "sibling did not resume on connection credit"
                    );
                } else {
                    ensure!(
                        received[sibling] == expected(&replies[sibling]),
                        "unfinished sibling"
                    );
                }
                if matches!(event, Event::Cancel(_)) {
                    ensure!(!replies[slot].delivered, "reset stream returned a reply");
                    if released[sibling] {
                        coverage.sibling_before_reset += 1;
                    } else {
                        coverage.sibling_after_reset += 1;
                    }
                } else {
                    ensure!(replies[slot].delivered, "lost resumed stream");
                    windows[slot] += 65535;
                    if !released[sibling] && replies[sibling].delivered {
                        coverage.first_reply[slot] += 1;
                    }
                }
                released[slot] = true;
            }
            Event::Flush(0) => {
                while let Some(frame) = frames.next_if(|frame| frame.step == step) {
                    let slot = match frame.sid {
                        1 => 0,
                        3 => 1,
                        _ => anyhow::bail!("unexpected HTTP/2 stream"),
                    };
                    ensure!(
                        frame.len > 0 && frame.len <= connection && frame.len <= windows[slot],
                        "DATA exceeded flow-control credit"
                    );
                    windows[slot] -= frame.len;
                    connection -= frame.len;
                    received[slot] += frame.len;
                }
            }
            Event::Flush(_)
            | Event::Work(_)
            | Event::Receive(_)
            | Event::AdvanceMs(_)
            | Event::InsertNode { .. }
            | Event::Build {}
            | Event::DrainTail {}
            | Event::ResumeRpc { .. }
            | Event::ResumeIndex(_) => {}
        }
    }
    ensure!(frames.next().is_none(), "DATA outside a connection flush");
    for slot in 0..2 {
        ensure!(
            released[slot] && received[slot] == expected(&replies[slot]),
            "wrong stream byte count"
        );
    }
    Ok(())
}

fn expected(reply: &Reply) -> usize {
    if reply.delivered {
        5 + reply.body.len()
    } else {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_bytes_must_respect_both_windows_and_the_survivor() {
        let events = [
            Event::Credit(1),
            Event::Credit(0),
            Event::Flush(0),
            Event::ConnectionCredit {},
            Event::Flush(0),
            Event::Cancel(1),
            Event::ResumeStream(0),
            Event::Flush(0),
        ];
        let frames = [
            Transfer {
                step: 2,
                sid: 3,
                len: 2,
            },
            Transfer {
                step: 4,
                sid: 1,
                len: 3,
            },
            Transfer {
                step: 4,
                sid: 3,
                len: 1,
            },
            Transfer {
                step: 7,
                sid: 1,
                len: 10,
            },
        ];
        let replies = [
            Reply {
                delivered: true,
                status: 0,
                body: vec![0; 8],
            },
            Reply {
                delivered: false,
                status: 0,
                body: vec![0; 8],
            },
        ];
        let mut coverage = Coverage::default();
        check(&mut coverage, &events, &frames, &replies, 2).unwrap();
        assert_eq!(coverage.first_credit, [0, 1]);
        assert_eq!(coverage.sibling_after_reset, 1);

        // A byte too many on the connection, a stream overrun after the
        // connection grant, misrouting after reset, and a missing tail.
        for (index, bad) in [
            (
                0,
                Transfer {
                    len: 3,
                    ..frames[0]
                },
            ),
            (
                1,
                Transfer {
                    len: 4,
                    ..frames[1]
                },
            ),
            (
                3,
                Transfer {
                    sid: 3,
                    ..frames[3]
                },
            ),
            (
                3,
                Transfer {
                    len: 9,
                    ..frames[3]
                },
            ),
            (
                3,
                Transfer {
                    step: 5,
                    ..frames[3]
                },
            ),
        ] {
            let mut corrupted = frames.clone();
            corrupted[index] = bad;
            assert!(check(&mut Coverage::default(), &events, &corrupted, &replies, 2).is_err());
        }
    }
}
