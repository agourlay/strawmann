use super::{Fixture, dense, num, q, query, ranked, records, status, write};
use anyhow::{Context, Result, ensure};
use qdrant_client::{Qdrant, config::QdrantConfig};
use std::time::Duration;

pub(super) async fn capacity(env: &mut Fixture<'_>) -> Result<()> {
    let name = env.dense().await?;
    let c = env.client();
    write(
        c,
        &name,
        (1..=4).map(|id| dense(id, [id as f32, 0.])).collect(),
    )
    .await?;
    for deleted in [false, true] {
        if deleted {
            c.delete_points(q::DeletePoints {
                collection_name: name.clone(),
                wait: Some(true),
                points: Some(vec![q::PointId::from(2_u64)].into()),
                ..Default::default()
            })
            .await?;
        }
        let before = records(c, &name, None).await?;
        ensure!(before.len() == 4 - usize::from(deleted), "wrong live count");
        // Tombstones retain their physical slot. An unrelated ID cannot use it.
        for _ in 0..2 {
            status(
                c.upsert_points(
                    q::UpsertPointsBuilder::new(
                        &name,
                        vec![dense(1, [99., 0.]), dense(5, [5., 0.])],
                    )
                    .wait(true),
                )
                .await,
                8,
            )?;
            ensure!(
                records(c, &name, None).await? == before,
                "partial write at capacity"
            );
        }
        write(c, &name, vec![dense(1, [7., 0.])]).await?;
    }
    write(c, &name, vec![dense(2, [8., 0.])]).await?;
    ranked(
        &c.query(query(&name, vec![1., 0.])).await?.result,
        &[(2, 8.), (1, 7.), (4, 4.), (3, 3.)],
    )
}

pub(super) async fn strict(env: &mut Fixture<'_>) -> Result<()> {
    let name = env.dense().await?;
    let c = env.client();
    write(
        c,
        &name,
        (1..=3).map(|i| dense(i, [i as f32, 0.])).collect(),
    )
    .await?;
    let before = records(c, &name, None).await?;
    for limit in [2_u32, 3] {
        let config = q::StrictModeConfig {
            enabled: Some(true),
            max_query_limit: Some(limit),
            upsert_max_batchsize: Some(limit.into()),
            ..Default::default()
        };
        ensure!(
            c.update_collection(q::UpdateCollection {
                collection_name: name.clone(),
                strict_mode_config: Some(config),
                ..Default::default()
            })
            .await?
            .result,
            "strict update declined"
        );
        let applied = c
            .collection_info(&name)
            .await?
            .result
            .and_then(|r| r.config)
            .and_then(|cfg| cfg.strict_mode_config)
            .context("strict config absent")?;
        ensure!(
            applied.enabled == Some(true)
                && applied.max_query_limit == Some(limit)
                && applied.upsert_max_batchsize == Some(limit.into()),
            "strict config {applied:?}"
        );
        for n in 1..=3_u32 {
            let result = c.query(query(&name, vec![1., 0.]).limit(n.into())).await;
            if n > limit {
                status(result, 3)?;
            } else {
                ranked(&result?.result, &[(3, 3.), (2, 2.), (1, 1.)][..n as usize])?;
            }
        }
        ensure!(
            before == records(c, &name, None).await?,
            "strict update changed data"
        );
        let update = (1..=3).map(|i| dense(i, [i as f32 + 3., 0.])).collect();
        if limit == 2 {
            status(
                c.upsert_points(q::UpsertPointsBuilder::new(&name, update).wait(true))
                    .await,
                3,
            )?;
            ensure!(
                before == records(c, &name, None).await?,
                "strict rejection leaked writes"
            );
        } else {
            write(c, &name, update).await?;
            ranked(
                &c.query(query(&name, vec![1., 0.]).limit(3)).await?.result,
                &[(3, 6.), (2, 5.), (1, 4.)],
            )?;
        }
    }
    Ok(())
}

async fn snapshot(c: &Qdrant, name: &str) -> Result<[i32; 2]> {
    let rows = records(c, name, None).await?;
    ensure!(rows.len() == 2, "missing concurrent rows");
    let mut result = [0; 2];
    for (i, row) in rows.into_iter().enumerate() {
        ensure!(
            num(row.id.as_ref())? == i as u64 + 1,
            "unexpected concurrent ID"
        );
        let Some(q::vectors_output::VectorsOptions::Vectors(named)) =
            row.vectors.and_then(|v| v.vectors_options)
        else {
            anyhow::bail!("missing concurrent vector")
        };
        let q::vector_output::Vector::Dense(v) = named
            .vectors
            .get("main")
            .context("missing main vector")?
            .clone()
            .into_vector()
        else {
            anyhow::bail!("wrong shape")
        };
        ensure!(
            v.data.len() == 2 && v.data[0] == -v.data[1] && v.data[0].fract() == 0.,
            "torn vector {:?}",
            v.data
        );
        result[i] = v.data[0] as i32;
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug)]
enum Schedule {
    LeftFirst,
    RightFirst,
    Together,
}

impl Schedule {
    fn allows(self, same: bool, middle: [i32; 2], end: [i32; 2]) -> bool {
        let start = [1, 2];
        let left = [3, 2];
        let right = if same { [4, 2] } else { [1, 4] };
        let left_then_right = if same { right } else { [3, 4] };
        let right_then_left = if same { left } else { [3, 4] };
        match self {
            Self::LeftFirst => middle == left && end == left_then_right,
            Self::RightFirst => middle == right && end == right_then_left,
            Self::Together => {
                (end == left_then_right && [start, left, end].contains(&middle))
                    || (end == right_then_left && [start, right, end].contains(&middle))
            }
        }
    }
}

#[test]
fn schedules_reject_lost_writes_and_stale_barrier_reads() {
    assert!(Schedule::Together.allows(true, [4, 2], [3, 2]));
    assert!(Schedule::Together.allows(false, [1, 2], [3, 4]));
    assert!(!Schedule::Together.allows(false, [3, 2], [1, 4]));
    assert!(!Schedule::Together.allows(true, [3, 4], [4, 2]));
    assert!(!Schedule::LeftFirst.allows(true, [1, 2], [4, 2]));
    assert!(!Schedule::RightFirst.allows(true, [4, 2], [4, 2]));
}

pub(super) async fn concurrency(env: &mut Fixture<'_>) -> Result<()> {
    let name = env.dense().await?;
    let client = || {
        let mut config = QdrantConfig::from_url(&env.session.url)
            .skip_compatibility_check()
            .timeout(Duration::from_secs(5));
        config.set_pool_size(1);
        Qdrant::new(config)
    };
    let (a, b, reader) = (client()?, client()?, env.client());
    for same in [false, true] {
        for schedule in [
            Schedule::LeftFirst,
            Schedule::RightFirst,
            Schedule::Together,
        ] {
            write(
                reader,
                &name,
                vec![dense(1, [1., -1.]), dense(2, [2., -2.])],
            )
            .await?;
            let left = write(&a, &name, vec![dense(1, [3., -3.])]);
            let right = write(&b, &name, vec![dense(if same { 1 } else { 2 }, [4., -4.])]);
            // Completion of the first write is the barrier in ordered schedules.
            // In the racing case a read can linearize at any prefix of either order.
            let middle = match schedule {
                Schedule::LeftFirst => {
                    left.await?;
                    let m = snapshot(reader, &name).await?;
                    right.await?;
                    m
                }
                Schedule::RightFirst => {
                    right.await?;
                    let m = snapshot(reader, &name).await?;
                    left.await?;
                    m
                }
                Schedule::Together => {
                    let (l, r, m) = tokio::join!(left, right, snapshot(reader, &name));
                    l?;
                    r?;
                    m?
                }
            };
            let end = snapshot(reader, &name).await?;
            ensure!(
                schedule.allows(same, middle, end),
                "{schedule:?} same={same} snapshot={middle:?} final={end:?}"
            );
        }
    }
    Ok(())
}
