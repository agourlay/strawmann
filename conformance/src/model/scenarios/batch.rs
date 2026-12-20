use super::{Fixture, dense, point, q, records, status, write};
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
    Ok(())
}
