use super::{Fixture, dense, point, q, query, ranked, records, status, write};
use crate::model::{
    batch::with_missing,
    state::{MissingKind, MissingQuery, Space},
};
use anyhow::{Result, ensure};
pub(super) async fn check(env: &mut Fixture<'_>, local: bool) -> Result<()> {
    let name = env.dense().await?;
    let c = env.client();
    write(c, &name, vec![dense(1, [2., 1.]), dense(2, [1., 3.])]).await?;
    let before = records(c, &name, None).await?;
    for index in 0..3 {
        let mut points = vec![dense(1, [7., 7.]), dense(3, [8., 8.])];
        points.insert(index, point(4, vec![9.]));
        let result = c
            .upsert_points(q::UpsertPointsBuilder::new(&name, points.clone()).wait(true))
            .await;
        status(result, 3)?;
        ensure!(
            records(c, &name, None).await? == before,
            "partial upsert at slot {index}"
        );
        if local {
            // Strawmann validates all operations before changing any rows.
            use q::points_update_operation::{Operation, PointStructList};
            let operations = points
                .into_iter()
                .map(|point| q::PointsUpdateOperation {
                    operation: Some(Operation::Upsert(PointStructList {
                        points: vec![point],
                        ..Default::default()
                    })),
                })
                .collect();
            status(
                c.update_points_batch(q::UpdateBatchPoints {
                    collection_name: name.clone(),
                    operations,
                    wait: Some(true),
                    ..Default::default()
                })
                .await,
                3,
            )?;
            ensure!(
                records(c, &name, None).await? == before,
                "partial write batch at slot {index}"
            );
        }
    }
    let valid = [
        query(&name, vec![1., 0.]).build(),
        query(&name, vec![0., 1.]).build(),
    ];
    let first = c.query(valid[0].clone()).await?.result;
    let last = c.query(valid[1].clone()).await?.result;
    ranked(&first, &[(1, 2.), (2, 1.)])?;
    ranked(&last, &[(2, 3.), (1, 1.)])?;
    for slot in 0..=2 {
        let missing = MissingQuery {
            slot,
            kind: MissingKind::Point,
            id: 200,
            space: Space::Main,
        };
        let slots = with_missing(c, &name, valid.to_vec(), missing).await?;
        for (hits, expected) in slots.iter().zip([&first, &last]) {
            ensure!(
                hits.iter()
                    .map(|h| (&h.id, h.score))
                    .eq(expected.iter().map(|h| (&h.id, h.score))),
                "batch results differ from separate query"
            );
        }
    }
    Ok(())
}
