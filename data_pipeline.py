"""Observed-only reconstruction of the released accounting definitions."""
import numpy as np
import pandas as pd

CELL = ['cohort_month', 'channel', 'primary_need']


def cutoff_tables(tables, cutoff):
    """Rebuild availability, never just filter a full-history fitted table."""
    end = pd.Timestamp(cutoff, tz='UTC')
    fields = {'people': ['record_created_at', 'attributes_recorded_at'],
              'subscription_periods': ['renewal_due_at'],
              'transactions': ['occurred_at'], 'product_events': ['occurred_at'],
              'feedback': ['submitted_at'], 'campaign_spend': ['spend_date'],
              'acquisition_attribution': ['credited_at'],
              'channel_holdouts': ['assigned_at', 'followup_end_at']}
    result = {}
    for name, dates in fields.items():
        df = tables[name].copy(deep=True)
        keep = np.ones(len(df), dtype=bool)
        for col in dates:
            t = pd.to_datetime(df[col], utc=True, format='mixed')
            keep &= (t <= end if col == 'followup_end_at' else t < end).to_numpy()
        result[name] = df.loc[keep].copy()
    return result


def observed_panel(tables, origin):
    """Match canonical first paid month, contractual membership and cash month."""
    origin = pd.Period(origin, freq='M')
    cutoff = (origin + 1).start_time.strftime('%Y-%m-%d')
    t = cutoff_tables(tables, cutoff)
    cash = t['transactions'].copy()
    first = cash.loc[cash.transaction_type.eq('payment') &
                     (cash.gross_amount - cash.discount_amount > 0)].sort_values(
                         ['occurred_at', 'transaction_id']).drop_duplicates('person_id')
    subjects = first[['person_id', 'occurred_at']].copy()
    subjects['cohort_month'] = pd.to_datetime(subjects.occurred_at).dt.strftime('%Y-%m-01')
    subjects = subjects.merge(t['people'][['person_id', 'primary_need']], on='person_id', validate='one_to_one')
    subjects = subjects.merge(t['acquisition_attribution'][['person_id','credited_campaign_id','source_type']],
                              on='person_id', validate='one_to_one')
    campaign = t['campaign_spend'][['campaign_id', 'channel']].drop_duplicates()
    if campaign.campaign_id.duplicated().any():
        raise ValueError('Conflicting campaign channels')
    subjects = subjects.merge(campaign, left_on='credited_campaign_id', right_on='campaign_id', how='left', validate='many_to_one')
    subjects['channel'] = subjects.channel.fillna(subjects.source_type)
    subjects = subjects[['person_id'] + CELL]
    if subjects[CELL].isna().any().any():
        raise ValueError('Missing acquisition attributes at origin')
    sizes = subjects.groupby(CELL).size().rename('n_acquired').reset_index()
    rows = []
    for row in sizes.to_dict('records'):
        for age, month in enumerate(pd.period_range(row['cohort_month'], origin, freq='M')):
            rows.append(row | {'calendar_month': month.start_time.strftime('%Y-%m-%d'), 'age_month': age})
    frame = pd.DataFrame(rows)
    periods = t['subscription_periods'].copy()
    periods['calendar_month'] = pd.to_datetime(periods.period_start).dt.strftime('%Y-%m-01')
    periods['retained'] = periods.renewal_outcome.eq('paid').astype(int)
    membership = periods.groupby(['person_id','calendar_month'], as_index=False).retained.max()
    membership = membership.merge(subjects, on='person_id', validate='many_to_one')
    retained = membership.groupby(CELL + ['calendar_month']).retained.sum().rename('n_retained').reset_index()
    cash['calendar_month'] = pd.to_datetime(cash.occurred_at).dt.strftime('%Y-%m-01')
    cash['gross_payment_revenue'] = np.where(cash.transaction_type.eq('payment'), cash.gross_amount-cash.discount_amount, 0.)
    cash['net_revenue'] = cash.gross_amount - cash.discount_amount - cash.refund_amount
    cash['contribution'] = cash.net_revenue - cash.variable_cost
    cash = cash.merge(subjects, on='person_id', validate='many_to_one')
    amounts = ['gross_payment_revenue','net_revenue','variable_cost','contribution']
    finances = cash.groupby(CELL + ['calendar_month'])[amounts].sum().reset_index()
    frame = frame.merge(retained, how='left', on=CELL+['calendar_month'], validate='one_to_one')
    frame = frame.merge(finances, how='left', on=CELL+['calendar_month'], validate='one_to_one')
    frame[['n_retained']+amounts] = frame[['n_retained']+amounts].fillna(0)
    frame['cohort_index'] = (pd.to_datetime(frame.cohort_month).dt.year-2024)*12 + pd.to_datetime(frame.cohort_month).dt.month-1
    return frame.sort_values(CELL+['age_month']).reset_index(drop=True)


def historical_grid(panel, horizon):
    rows = []
    for _, group in panel.groupby(CELL, sort=True):
        last = group.iloc[-1]
        origin = pd.Period(last.calendar_month, freq='M')
        for ahead in range(1, horizon+1):
            rows.append({k: last[k] for k in CELL} | {
                'calendar_month': (origin+ahead).start_time.strftime('%Y-%m-%d'),
                'age_month': int(last.age_month)+ahead,
                'n_acquired': int(last.n_acquired), 'origin_retained': int(last.n_retained)})
    return pd.DataFrame(rows)
