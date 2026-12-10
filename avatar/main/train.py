# avatar training. every epoch shuffles two passes (Model.forward routes on the kind of the sample):
#   head pass: the LivePortrait face frames of cfg.head_splits + the open / closed captured face-patch anchors
#   body pass: the SCAIL-2 frames of cfg.body_splits + the cfg.real_splits full images with their SR part crops
# starts from scratch, or with --init_epoch continues from snapshot_{init_epoch} in the same model_dir.
# one Adam for both passes; each pass updates its own rows only (PERSONA.row_mask_head / row_mask_body): its gradient is
# masked, and the update is reverted outside the mask. the per-frame SMFLIX params of the generated splits are trained, the
# captured family stays at the preprocess fit. MLP + triplane are trained by both passes.
import argparse
import os
import os.path as osp
import glob
import cv2
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from config import cfg
from base import Trainer
import model as model_lib

# ---- args ----
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--init_epoch', type=int, dest='init_epoch', default=None)  # default: from scratch
    parser.add_argument('--resume', dest='resume', action='store_true') # with --init_epoch: continue that snapshot as saved (per-frame params, Adam state)
    parser.add_argument('--parts', type=str, dest='parts', default='all')  # 'all', 'none' or a comma-separated subset of cfg.parts_patch_names
    parser.add_argument('--head_only', dest='head_only', action='store_true') # no body frames / real anchors: the head pass only
    parser.add_argument('--num_epoch', type=int, dest='num_epoch', default=None) # default: cfg.num_epoch
    args = parser.parse_args()
    assert args.subject_id, "Please set subject ID"
    assert not args.resume or args.init_epoch is not None, '--resume needs --init_epoch'
    return args

def get_latest_epoch(model_dir):
    epochs = [int(osp.basename(x)[len('snapshot_'):-len('.pth')]) for x in glob.glob(osp.join(model_dir, 'snapshot_*.pth'))]
    assert epochs, 'no snapshot in ' + model_dir
    return max(epochs)

# ---- helpers ----
def save_vis(trainer, epoch):
    # sanity renders [img | img_refined | GT]: every anchor once, every cfg.vis_interval-th face frame and body frame
    dataset = trainer.batch_generator.dataset
    seen, count, idxs = set(), {}, []
    for i, x in enumerate(dataset.frame_idx_list):
        key = (x['kind'], x['split'], int(x['frame_idx']))
        if key in seen:
            continue
        seen.add(key)
        count[x['kind']] = count.get(x['kind'], 0) + 1
        if x['kind'].endswith('anchor') or count[x['kind']] % cfg.vis_interval == 1:
            idxs.append(i)
    loader = DataLoader(Subset(dataset, idxs), batch_size=1, shuffle=False, num_workers=cfg.num_thread)
    save_path = osp.join(cfg.vis_dir, cfg.subject_id + '_sr', 'epoch_' + str(epoch))
    os.makedirs(save_path, exist_ok=True)

    trainer.model.eval()
    with torch.no_grad():
        for data in loader:
            out = trainer.model(data, 'test')
            vis = torch.cat((out['img'][0], out['img_refined'][0], data['img'][0].cuda()), 2)
            vis = vis.cpu().numpy().transpose(1,2,0)[:,:,::-1] * 255
            cv2.imwrite(osp.join(save_path, '%s_%s_%d.png' % (data['kind'][0], data['split'][0], int(data['frame_idx'][0]))), vis)
    trainer.model.train()
    for module in trainer.model.module.eval_modules:
        module.eval()
    trainer.logger.info('Write sanity renders into {}'.format(save_path))

# ---- main ----
def main():
    args = parse_args()
    init_epoch = args.init_epoch # None: from scratch, no snapshot (cfg.end_epoch = cfg.num_epoch)
    if args.head_only:
        cfg.body_splits, cfg.real_splits = (), ()
    if args.num_epoch is not None:
        cfg.num_epoch = args.num_epoch
    cfg.set_args(args.subject_id, is_train=True, init_epoch=init_epoch, parts=args.parts)
    cfg.resume = args.resume

    trainer = Trainer()
    trainer._make_batch_generator()
    trainer._make_model()
    tot_itr = (cfg.end_epoch - trainer.start_epoch) * len(trainer.batch_generator)
    counts = {}
    for x in trainer.batch_generator.dataset.frame_idx_list:
        key = x['kind'] + ':' + x['split']
        counts[key] = counts.get(key, 0) + 1
    persona = trainer.model.module.persona
    trainer.logger.info('train from %s: epochs %d-%d, lr %g, parts %s' % ('scratch' if init_epoch is None else 'snapshot_%d%s' % (init_epoch, ' (resume)' if args.resume else ''), trainer.start_epoch, cfg.end_epoch-1, cfg.lr, ','.join(cfg.body_patch_dirs.values()) or 'none'))
    trainer.logger.info('rows: head pass %d, body pass %d' % (int(persona.row_mask_head.sum()), int(persona.row_mask_body.sum())))
    trainer.logger.info('itr per epoch by kind: ' + ', '.join('%s %d' % kv for kv in sorted(counts.items())))

    # every loss term of every iteration: tensorboard --logdir output/log overlays the subjects
    writer = SummaryWriter(osp.join(cfg.log_dir, 'tb'))

    for epoch in range(trainer.start_epoch, cfg.end_epoch):
        trainer.tot_timer.tic()
        trainer.read_timer.tic()

        # a progress bar instead of one log line per iteration
        epoch_loss = {} # the last loss dict of each kind, logged once at the end of the epoch
        pbar = tqdm(trainer.batch_generator, desc='epoch %d/%d' % (epoch+1, cfg.end_epoch))
        for itr, data in enumerate(pbar):
            trainer.read_timer.toc()
            trainer.gpu_timer.tic()

            # set learning rate (iteration count relative to this run)
            cur_itr = (epoch - trainer.start_epoch) * len(trainer.batch_generator) + itr
            trainer.set_lr(cur_itr, tot_itr)

            # forward. one pass per iteration (batch_size 1): head frames / face-patch anchors -> the head rows,
            # body frames / real anchors -> the body rows
            model_lib.DEBUG_VIS_TAG = 'epoch%d' % epoch
            head_itr = data['kind'][0].startswith('head')
            optimizer = trainer.optimizer # one Adam for both passes
            optimizer.zero_grad()
            loss = trainer.model(data, 'train')
            loss = {k:loss[k].mean() for k in loss}

            # backward and update. keep each pass inside its own rows: the head pass must not drag the shoulders through the
            # full-mesh laplacian or the shoulders at the bottom of the face crop, and the body pass must not redo the head
            sum(loss[k] for k in loss).backward()
            row_mask = persona.row_mask_head if head_itr else persona.row_mask_body
            row_params = (persona.mean_offset, persona.scale, persona.rgb, persona.rgb_aux, persona.seg)
            for param in row_params:  # the rows this pass does not own get no gradient of it
                if param.grad is not None:
                    param.grad.mul_(row_mask)
            before = [param.detach().clone() for param in row_params]
            optimizer.step()
            # the mask has to be applied to the update as well: with eps=1e-15 Adam's step size comes from m/sqrt(v), so a
            # gradient scaled down by the mask still produces a nearly full-size step (measured: rows at mask 0.003 moved the
            # full lr). scaling the parameter change is what makes a graded mask, and an exact zero, mean what it says
            with torch.no_grad():
                for param, prev in zip(row_params, before):
                    param.copy_(prev + (param - prev) * row_mask)

            # log. live totals on the bar; the breakdown is logged once per epoch below
            trainer.gpu_timer.toc()
            kind = data['kind'][0]
            epoch_loss[kind] = {k: v.detach() for k,v in loss.items()}
            total = float(sum(loss.values()))
            pbar.set_postfix(kind=kind,
                             loss='%.4f' % total,
                             lr='%g' % optimizer.param_groups[0]['lr'])

            # tensorboard. one section per (kind, split): a batch holds a single kind, and the two real splits sit at
            # different loss levels, so a shared tag would be a sawtooth. x axis: the iteration of this run, from 0, so
            # that runs overlay whatever snapshot they continue from
            step = cur_itr + (trainer.start_epoch * len(trainer.batch_generator) if cfg.resume else 0)
            tag = kind + '.' + data['split'][0]
            for k, v in loss.items():
                writer.add_scalar(tag + '/' + k, v.item(), step)
            writer.add_scalar(tag + '/total', total, step)
            writer.add_scalar('total/' + kind, total, step)
            for group in optimizer.param_groups:
                if not group['name'].startswith('smflix_param_'): # the avatar groups; the per-frame ones share their schedule
                    writer.add_scalar('lr/' + group['name'], group['lr'], step)

            trainer.tot_timer.toc()
            trainer.tot_timer.tic()
            trainer.read_timer.tic()

        # one summary line per epoch (console + output/log/): the timer breakdown tqdm's it/s does not cover,
        # and the last loss dict of every kind, since each pass has its own terms
        pbar.close()
        trainer.logger.info('Epoch %d/%d done: %d itr speed: %.2f(%.2fs r%.2f)s/itr %.2fh/epoch' % (
            epoch+1, cfg.end_epoch, trainer.itr_per_epoch,
            trainer.tot_timer.average_time, trainer.gpu_timer.average_time, trainer.read_timer.average_time,
            trainer.tot_timer.average_time / 3600. * trainer.itr_per_epoch))
        for kind in sorted(epoch_loss):
            trainer.logger.info('  ' + kind + ': ' + ' '.join('%s: %.4f' % ('loss_' + k, v) for k,v in epoch_loss[kind].items()))

        # save model (same model_dir, epoch numbering continues after the loaded snapshot)
        trainer.save_model({
            'epoch': epoch,
            'network': trainer.model.module.state_dict(),
            'optimizer': trainer.optimizer.state_dict(),
        }, epoch)
        save_vis(trainer, epoch)
        writer.flush()
    writer.close()

if __name__ == "__main__":
    main()
